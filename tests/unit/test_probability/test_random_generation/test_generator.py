"""PCG64 against its published output and NumPy, and inverse-transform sampling."""

# ruff: noqa: PLR6301

import math

import numpy as np
import pytest

from puremaths.probability.interface import ContinuousDistribution, FiniteDiscreteDistribution
from puremaths.probability.random_generation import Generator


LIST_PUBLISHED = [
    0x86B1DA1D72062B68,
    0x1304AA46C9853D39,
    0xA3670E9E0DD50358,
    0xF9090E529A7DAE00,
    0xC85B9FD837996F2C,
    0x606121F8E3919196,
]


class Exponential(ContinuousDistribution):
    """The exponential law of rate 2, unbounded above."""

    def pdf(self, x: float) -> float:
        """Return the density."""
        return 2.0 * math.exp(-2.0 * x) if x >= 0.0 else 0.0

    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)``."""
        return -math.expm1(-2.0 * x) if x >= 0.0 else 0.0

    def _ppf(self, q: float) -> float:
        """Return the quantile."""
        return math.inf if q == 1.0 else -math.log1p(-q) / 2.0

    def mean(self) -> float:
        """Return the mean."""
        return 0.5

    def var(self) -> float:
        """Return the variance."""
        return 0.25

    def support(self) -> tuple[float, float]:
        """Return the bounds."""
        return (0.0, math.inf)


class ThreePoint(FiniteDiscreteDistribution):
    """Masses 0.2, 0.3 and 0.5 at 1, 2 and 3."""

    def pmf(self, x: float) -> float:
        """Return the mass at ``x``."""
        return {1: 0.2, 2: 0.3, 3: 0.5}.get(x, 0.0)

    def points(self) -> tuple[float, ...]:
        """Return the points."""
        return (1, 2, 3)


def _kolmogorov_distance(arr_sample: np.ndarray, *, arr_cdf: np.ndarray) -> float:
    """Return the largest gap between the empirical cdf and ``arr_cdf`` of the sorted sample."""
    int_size = arr_sample.size
    arr_above = np.arange(1, int_size + 1) / int_size - arr_cdf
    arr_below = arr_cdf - np.arange(int_size) / int_size
    return float(max(arr_above.max(), arr_below.max()))


def _constant(int_output: int, *, cls_patch: pytest.MonkeyPatch) -> Generator:
    """Return a generator whose every output is ``int_output``."""
    cls_generator = Generator(0)
    cls_patch.setattr(cls_generator, "_draw_integers", lambda int_count: [int_output] * int_count)
    return cls_generator


@pytest.fixture
def exponential() -> Exponential:
    """Return the exponential law."""
    return Exponential()


def test_output_matches_the_published_reference() -> None:
    """The first six values of the pcg-c demo, seed 42 and stream 54."""
    cls_generator = Generator(42, int_stream=54)
    assert [cls_generator.next_integer() for _ in range(6)] == LIST_PUBLISHED


@pytest.mark.parametrize("int_seed", [0, 1, 12345, 2**128 - 1])
def test_output_matches_numpy_from_the_same_state(int_seed: int) -> None:
    """A thousand outputs from NumPy's PCG64 started at our state."""
    cls_generator = Generator(int_seed, int_stream=7)
    cls_oracle = np.random.PCG64()
    cls_oracle.state = {
        "bit_generator": "PCG64",
        "state": {"state": cls_generator._int_state, "inc": cls_generator._int_increment},
        "has_uint32": 0,
        "uinteger": 0,
    }
    list_ours = [cls_generator.next_integer() for _ in range(1000)]
    assert list_ours == cls_oracle.random_raw(1000).tolist()


@pytest.mark.parametrize(("int_stream", "bool_same"), [(0, True), (1, False)])
def test_a_seed_and_stream_fix_the_sequence(*, int_stream: int, bool_same: bool) -> None:
    """Equal arguments repeat the sequence; another stream does not."""
    arr_first = Generator(9).uniform(20)
    assert np.array_equal(arr_first, Generator(9, int_stream=int_stream).uniform(20)) is bool_same


@pytest.mark.parametrize(("int_seed", "int_stream"), [(-1, 0), (2**128, 0), (0, -1), (0, 2**127)])
def test_a_seed_or_stream_out_of_range_raises(*, int_seed: int, int_stream: int) -> None:
    """The state has 128 bits."""
    with pytest.raises(ValueError, match="int_seed"):
        Generator(int_seed, int_stream=int_stream)


def test_a_negative_size_raises() -> None:
    """There is no negative number of draws."""
    with pytest.raises(ValueError, match="int_size"):
        Generator(1).uniform(-1)


@pytest.mark.parametrize(
    ("int_output", "float_expected"), [(0, 2.0**-53), (2**64 - 1, 1.0 - 2.0**-53)]
)
def test_the_extreme_outputs_stay_inside_the_open_interval(
    monkeypatch: pytest.MonkeyPatch, *, int_output: int, float_expected: float
) -> None:
    """Neither 0 nor 1 can be drawn."""
    cls_generator = _constant(int_output, cls_patch=monkeypatch)
    assert cls_generator.uniform(1).tolist() == [float_expected]


@pytest.mark.parametrize("int_output", [0, 2**64 - 1])
def test_rvs_at_the_extreme_uniforms_is_finite(
    exponential: Exponential, *, monkeypatch: pytest.MonkeyPatch, int_output: int
) -> None:
    """An unbounded law never returns ``inf`` from an endpoint."""
    cls_generator = _constant(int_output, cls_patch=monkeypatch)
    assert np.isfinite(exponential.rvs(1, cls_generator=cls_generator)).all()


def test_rvs_is_the_quantile_of_the_uniforms(exponential: Exponential) -> None:
    """``rvs = ppf(U)``."""
    arr_want = -np.log1p(-Generator(3).uniform(50)) / 2.0
    assert exponential.rvs(50, cls_generator=Generator(3)) == pytest.approx(arr_want)


def test_rvs_of_a_continuous_law_passes_a_kolmogorov_test(exponential: Exponential) -> None:
    """The 1 percent critical value is ``1.63 / sqrt(n)``."""
    arr_sample = np.sort(exponential.rvs(5000, cls_generator=Generator(2026)))
    float_distance = _kolmogorov_distance(arr_sample, arr_cdf=-np.expm1(-2.0 * arr_sample))
    assert float_distance < 1.63 / math.sqrt(5000)


def test_rvs_of_a_discrete_law_has_its_masses() -> None:
    """Frequencies within 0.02 of 0.2, 0.3 and 0.5."""
    arr_sample = ThreePoint().rvs(4000, cls_generator=Generator(5))
    arr_share = np.bincount(arr_sample.astype(int), minlength=4)[1:] / 4000
    assert arr_share == pytest.approx([0.2, 0.3, 0.5], abs=0.02)


def test_rvs_of_size_zero_is_empty(exponential: Exponential) -> None:
    """No draws is an empty array."""
    assert exponential.rvs(0, cls_generator=Generator(1)).shape == (0,)


@pytest.mark.parametrize("int_terms", [2, 3, 6, 12])
def test_the_sum_of_uniforms_has_mean_half_n_and_variance_n_over_12(int_terms: int) -> None:
    """The book's illustration of the central limit theorem, to within 5 percent."""
    arr_sum = Generator(11).uniform(8000 * int_terms).reshape(-1, int_terms).sum(axis=1)
    assert [arr_sum.mean(), arr_sum.var()] == pytest.approx(
        [int_terms / 2, int_terms / 12], rel=0.05
    )


def test_the_sum_of_two_uniforms_is_triangular() -> None:
    """Kolmogorov distance to the triangular cdf on ``[0, 2]``."""
    arr_sum = np.sort(Generator(13).uniform(40000).reshape(-1, 2).sum(axis=1))
    arr_cdf = np.where(arr_sum <= 1.0, arr_sum**2 / 2.0, 1.0 - (2.0 - arr_sum) ** 2 / 2.0)
    assert _kolmogorov_distance(arr_sum, arr_cdf=arr_cdf) < 1.63 / math.sqrt(20000)


def test_uniforms_pass_a_kolmogorov_test() -> None:
    """Against the uniform cdf."""
    arr_sample = np.sort(Generator(17).uniform(20000))
    assert _kolmogorov_distance(arr_sample, arr_cdf=arr_sample) < 1.63 / math.sqrt(20000)
