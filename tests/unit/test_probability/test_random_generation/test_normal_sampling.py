"""Box-Muller and correlated normals, with fixed seeds."""

import math

import numpy as np
import pytest
from scipy import stats

from puremaths.probability.random_generation import (
    Generator,
    box_muller,
    correlated_normals,
)


LIST_FACTOR = [[2.0, 0.0], [1.2, 1.6]]


def test_box_muller_is_the_transform_of_consecutive_uniforms() -> None:
    """One pair of uniforms gives the cosine and the sine."""
    float_u1, float_u2 = Generator(4).uniform(2).tolist()
    float_radius = math.sqrt(-2.0 * math.log(float_u1))
    list_want = [
        float_radius * math.cos(2.0 * math.pi * float_u2),
        float_radius * math.sin(2.0 * math.pi * float_u2),
    ]
    assert box_muller(2, cls_generator=Generator(4)) == pytest.approx(list_want)


def test_box_muller_passes_a_kolmogorov_test() -> None:
    """Against the standard normal cdf."""
    arr_sample = box_muller(20000, cls_generator=Generator(21))
    assert stats.kstest(arr_sample, "norm").pvalue > 0.01


@pytest.mark.parametrize("int_size", [0, 1, 7, 8])
def test_box_muller_returns_the_size_asked(int_size: int) -> None:
    """An odd size drops the last value."""
    assert box_muller(int_size, cls_generator=Generator(1)).shape == (int_size,)


@pytest.mark.parametrize("int_output", [0, 2**64 - 1])
def test_box_muller_is_finite_at_the_extreme_uniforms(
    monkeypatch: pytest.MonkeyPatch, *, int_output: int
) -> None:
    """``log(0)`` cannot happen."""
    cls_generator = Generator(0)
    monkeypatch.setattr(
        cls_generator, "_draw_integers", lambda int_count: [int_output] * int_count
    )
    assert np.isfinite(box_muller(2, cls_generator=cls_generator)).all()


def test_correlated_normals_have_the_covariance_of_the_factor() -> None:
    """``A A^T`` is ``[[4, 2.4], [2.4, 4]]``."""
    arr_sample = correlated_normals(LIST_FACTOR, int_size=50000, cls_generator=Generator(31))
    assert np.cov(arr_sample.T) == pytest.approx(np.array([[4.0, 2.4], [2.4, 4.0]]), abs=0.1)


def test_correlated_normals_are_the_factor_times_the_normals() -> None:
    """Each draw is ``A z``."""
    arr_normal = box_muller(6, cls_generator=Generator(8)).reshape(3, 2)
    arr_draw = correlated_normals(LIST_FACTOR, int_size=3, cls_generator=Generator(8))
    assert arr_draw == pytest.approx(arr_normal @ np.array(LIST_FACTOR).T)


def test_a_rectangular_factor_gives_one_column_per_row() -> None:
    """Three variables driven by one normal."""
    arr_draw = correlated_normals([[1], [2], [3]], int_size=4, cls_generator=Generator(2))
    assert arr_draw == pytest.approx(np.outer(arr_draw[:, 0], [1, 2, 3]))


def test_no_draws_of_a_factor_give_an_empty_matrix() -> None:
    """The columns are still the variables."""
    arr_draw = correlated_normals(LIST_FACTOR, int_size=0, cls_generator=Generator(2))
    assert arr_draw.shape == (0, 2)


@pytest.mark.parametrize(
    ("array_factor", "int_size", "str_match"),
    [
        ([1.0, 2.0], 1, "array_factor"),
        ([[]], 1, "array_factor"),
        ([[math.nan]], 1, "finite"),
        ([[1.0]], -1, "int_size"),
    ],
)
def test_invalid_correlated_input_raises(
    *, array_factor: list, int_size: int, str_match: str
) -> None:
    """A vector, an empty or a NaN factor, and a negative size."""
    with pytest.raises(ValueError, match=str_match):
        correlated_normals(array_factor, int_size=int_size, cls_generator=Generator(1))


@pytest.mark.parametrize("int_size", [-1, -2])
def test_box_muller_refuses_a_negative_size(int_size: int) -> None:
    """There is no negative number of draws."""
    with pytest.raises(ValueError, match="int_size"):
        box_muller(int_size, cls_generator=Generator(1))
