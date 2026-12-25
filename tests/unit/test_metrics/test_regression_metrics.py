"""Regression metrics and information criteria against scikit-learn, SciPy and hand values."""

import math

import numpy as np
import pytest
from scipy import stats
from sklearn import metrics

from puremaths.metrics.regression_metrics import (
    akaike_information_criterion,
    bayesian_information_criterion,
    gaussian_log_likelihood,
    mean_absolute_error,
    mean_squared_error,
    r_squared,
)


LIST_PAIRED = [mean_squared_error, mean_absolute_error, r_squared, gaussian_log_likelihood]
INT_CASES = 300


def _generated_pair(cls_generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return observations and predictions of random length, magnitude and offset."""
    int_n = int(cls_generator.integers(2, 60))
    float_scale = 10.0 ** cls_generator.uniform(-100, 100)
    array_y = float_scale * (cls_generator.normal(size=int_n) + cls_generator.uniform(-5, 5))
    float_noise = 10.0 ** cls_generator.uniform(-3, 1)
    return array_y, array_y + float_scale * float_noise * cls_generator.normal(size=int_n)


def _oracle_log_likelihood(*tuple_pair: np.ndarray) -> float:
    """Sum the normal log-densities at the maximum-likelihood standard deviation."""
    array_y, array_predicted = tuple_pair
    array_residuals = array_y - array_predicted
    float_scale = math.sqrt((array_residuals**2).sum() / array_y.size)
    return float(stats.norm.logpdf(array_residuals, scale=float_scale).sum())


DICT_ORACLES = {
    mean_squared_error: metrics.mean_squared_error,
    mean_absolute_error: metrics.mean_absolute_error,
    r_squared: metrics.r2_score,
    gaussian_log_likelihood: _oracle_log_likelihood,
}


@pytest.mark.parametrize("func", LIST_PAIRED)
def test_regression_metrics_generated_input_matches_oracle(func: object) -> None:
    """Every generated case is compared: none is skipped and none may raise.

    Parameters
    ----------
    func : object
        Metric under test.
    """
    cls_generator = np.random.default_rng(seed=21)
    list_pairs = [_generated_pair(cls_generator) for _ in range(INT_CASES)]
    list_expected = [DICT_ORACLES[func](array_y, predicted) for array_y, predicted in list_pairs]
    list_result = [func(array_y, array_y_predicted=predicted) for array_y, predicted in list_pairs]
    assert list_result == pytest.approx(list_expected, rel=1e-11, abs=0.0)


@pytest.mark.parametrize(
    ("func", "float_residual"),
    [(mean_squared_error, 2.0**-520), (mean_absolute_error, 2.0**-1040)],
)
def test_regression_metrics_exact_subnormal_result_is_returned(
    *, func: object, float_residual: float
) -> None:
    """A result below the normal range that ``float64`` holds exactly is not an underflow.

    Parameters
    ----------
    func : object
        Metric under test.
    float_residual : float
        A residual whose score is ``2**-1040``.
    """
    assert func([float_residual], array_y_predicted=[0.0]) == 2.0**-1040


@pytest.mark.parametrize(
    ("func", "list_residuals"),
    [
        (mean_squared_error, [(1.0 + 2.0**-40) * 2.0**-520]),
        (mean_absolute_error, [2.0**-1074, 2.0**-1073]),
        (mean_absolute_error, [2.0**-1074, 0.0]),
    ],
    ids=["inexact-square", "inexact-mean", "rounds-to-zero"],
)
def test_regression_metrics_inexact_subnormal_result_raises(
    *, func: object, list_residuals: list[float]
) -> None:
    """A subnormal result that loses bits, or vanishes, has no accurate ``float64`` value.

    Parameters
    ----------
    func : object
        Metric under test.
    list_residuals : list[float]
        Residuals whose score cannot be held exactly.
    """
    with pytest.raises(ArithmeticError, match="not representable"):
        func(list_residuals, array_y_predicted=[0.0] * len(list_residuals))


def test_regression_metrics_perfect_prediction_gives_zero_error_and_unit_r_squared() -> None:
    """The acceptance case of the issue."""
    list_y = [1.0, 2.0, 4.0]
    assert [
        mean_squared_error(list_y, array_y_predicted=list_y),
        mean_absolute_error(list_y, array_y_predicted=list_y),
        r_squared(list_y, array_y_predicted=list_y),
    ] == [0.0, 0.0, 1.0]


@pytest.mark.parametrize("list_predicted", [[3.0, 3.0], [3.0, 4.0]])
def test_r_squared_constant_observations_raises(list_predicted: list[float]) -> None:
    """``0/0`` and ``x/0`` both raise, where scikit-learn returns 1.0 and 0.0.

    Parameters
    ----------
    list_predicted : list[float]
        A perfect and an imperfect prediction of a constant.
    """
    with pytest.raises(ValueError, match="constant"):
        r_squared([3.0, 3.0], array_y_predicted=list_predicted)


def test_r_squared_large_offset_keeps_the_spread() -> None:
    """An offset of 1e15 does not round the total sum of squares away."""
    array_y = 1e15 + np.array([0.0, 1.0, 2.0])
    assert r_squared(array_y, array_y_predicted=array_y + [0.0, 1.0, 0.0]) == 0.5


@pytest.mark.parametrize(
    ("list_y", "list_predicted"),
    [
        ([], []),
        ([1.0, 2.0], [1.0]),
        ([[1.0, 2.0]], [[1.0, 2.0]]),
        ([1.0, math.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, math.inf]),
    ],
    ids=["empty", "lengths", "two-dimensional", "nan", "infinity"],
)
@pytest.mark.parametrize("func", LIST_PAIRED)
def test_regression_metrics_invalid_input_raises(
    *, func: object, list_y: list, list_predicted: list
) -> None:
    """Empty, unequal, 2-D and non-finite inputs are refused.

    Parameters
    ----------
    func : object
        Metric under test.
    list_y : list
        Observed values.
    list_predicted : list
        Predicted values.
    """
    with pytest.raises(ValueError, match="expected|same length"):
        func(list_y, array_y_predicted=list_predicted)


@pytest.mark.parametrize("func", LIST_PAIRED)
def test_regression_metrics_overflowing_residual_raises(func: object) -> None:
    """A residual beyond ``float64`` raises instead of becoming infinity.

    Parameters
    ----------
    func : object
        Metric under test.
    """
    with pytest.raises(ArithmeticError, match="residual"):
        func([1e308, 0.0], array_y_predicted=[-1e308, 0.0])


@pytest.mark.parametrize("float_residual", [1e200, 1e-200], ids=["overflow", "underflow"])
def test_mean_squared_error_unrepresentable_square_raises(float_residual: float) -> None:
    """Neither infinity nor a false zero is returned.

    Parameters
    ----------
    float_residual : float
        A residual whose square is outside ``float64``.
    """
    with pytest.raises(ArithmeticError, match="not representable"):
        mean_squared_error([float_residual], array_y_predicted=[0.0])


@pytest.mark.parametrize(
    ("func", "float_expected"),
    [
        (mean_absolute_error, 1.5e308),
        (r_squared, 0.0),
        (gaussian_log_likelihood, -(math.log(2 * math.pi) + 2 * math.log(1.5e308) + 1.0)),
    ],
)
def test_regression_metrics_huge_values_stay_exact_where_representable(
    *, func: object, float_expected: float
) -> None:
    """Intermediate squares and sums beyond ``float64`` do not spoil these results.

    Parameters
    ----------
    func : object
        Metric under test.
    float_expected : float
        Its value for observations of magnitude 1.5e308 predicted as zero.
    """
    float_result = func([1.5e308, -1.5e308], array_y_predicted=[0.0, 0.0])
    assert float_result == pytest.approx(float_expected)


def test_r_squared_overflowing_ratio_raises() -> None:
    """A fit infinitely worse than the mean has no ``float64`` value."""
    with pytest.raises(ArithmeticError, match="not representable"):
        r_squared([0.0, 1e-300], array_y_predicted=[1e300, 1e300])


def test_gaussian_log_likelihood_perfect_fit_raises() -> None:
    """A zero residual variance makes the likelihood unbounded."""
    with pytest.raises(ValueError, match="unbounded"):
        gaussian_log_likelihood([1.0, 2.0], array_y_predicted=[1.0, 2.0])


def test_akaike_information_criterion_matches_definition() -> None:
    """``2k - 2 ln L``."""
    assert akaike_information_criterion(-12.5, int_parameters=3) == 31.0


def test_bayesian_information_criterion_matches_definition() -> None:
    """``k ln n - 2 ln L``."""
    float_result = bayesian_information_criterion(-12.5, int_parameters=3, int_observations=50)
    assert float_result == pytest.approx(3 * math.log(50) + 25.0)


@pytest.mark.parametrize(
    ("float_log_likelihood", "int_parameters", "int_observations"),
    [(math.nan, 1, 5), (math.inf, 1, 5), (-1.0, -1, 5), (-1.0, 1, 0)],
)
def test_bayesian_information_criterion_invalid_input_raises(
    *, float_log_likelihood: float, int_parameters: int, int_observations: int
) -> None:
    """Non-finite likelihoods and impossible counts are refused.

    Parameters
    ----------
    float_log_likelihood : float
        Log-likelihood.
    int_parameters : int
        Parameter count.
    int_observations : int
        Observation count.
    """
    with pytest.raises(ValueError, match="int_"):
        bayesian_information_criterion(
            float_log_likelihood,
            int_parameters=int_parameters,
            int_observations=int_observations,
        )


def test_akaike_information_criterion_overflow_raises() -> None:
    """Twice a huge log-likelihood is not a ``float64``."""
    with pytest.raises(ArithmeticError, match="not representable"):
        akaike_information_criterion(-1e308, int_parameters=1)
