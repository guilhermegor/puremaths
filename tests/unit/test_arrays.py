"""Accepted and rejected inputs of ``as_float_array``, plus the ruff dependency boundary."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from puremaths._internal.utils.arrays import as_float_array, as_sample


PATH_REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "tuple_case",
    [
        ([1, 2, 3], [1.0, 2.0, 3.0]),
        ((1.5, 2), [1.5, 2.0]),
        (range(3), [0.0, 1.0, 2.0]),
        (np.array([1, 2], dtype=np.int64), [1.0, 2.0]),
        ([[1, 2], [3, 4]], [[1.0, 2.0], [3.0, 4.0]]),
        (["1.5", "2"], [1.5, 2.0]),
        ([np.float16(1.234), "1"], [float(np.float16(1.234)), 1.0]),
        ([np.float32(1.1), "1"], [float(np.float32(1.1)), 1.0]),
        ([True, "1"], [1.0, 1.0]),
        ([b"2", 1], [2.0, 1.0]),
        ([[np.float16(1.234)], ["1"]], [[float(np.float16(1.234))], [1.0]]),
        (np.array([b"1.5"]), [1.5]),
        (np.array([1, 2.5], dtype=object), [1.0, 2.5]),
    ],
)
def test_as_float_array_ordered_input_returns_float_array(tuple_case: tuple) -> None:
    """Every ordered container becomes a float64 array with the same values."""
    array_input, list_expected = tuple_case
    np.testing.assert_array_equal(
        as_float_array(array_input), np.array(list_expected, dtype=np.float64), strict=True
    )


@pytest.mark.parametrize("array_input", [{"a": 1}, {1, 2}, frozenset({1})])
def test_as_float_array_unordered_input_raises_type_error(array_input: object) -> None:
    """dict, set and frozenset have no element order, so they are refused."""
    with pytest.raises(TypeError, match="not accepted as an array input"):
        as_float_array(array_input)


@pytest.mark.parametrize(
    "array_input",
    [
        np.array([1 + 2j, 3 + 0j], dtype=np.complex64),
        np.array([1 + 2j, 3 + 0j], dtype=np.complex128),
        np.array([1.0, np.complex64(2j)], dtype=object),
        np.array([1.0, 2j], dtype=object),
        [1 + 2j, 3 + 0j],
        [np.complex64(1 + 2j)],
        [1j, "1"],
        [1 + 0j, "1"],
        [np.complex128(1 + 2j), "1"],
        [np.complex128(1), b"1"],
        [[1j], ["1"]],
        1 + 2j,
    ],
)
def test_as_float_array_complex_input_raises_type_error(array_input: object) -> None:
    """A complex value is refused instead of losing its imaginary part."""
    with pytest.raises(TypeError, match="complex values are not accepted"):
        as_float_array(array_input)


def test_as_float_array_float64_array_returns_same_object() -> None:
    """A float64 array is passed through without a copy."""
    array_input = np.array([1.0, 2.0])
    assert as_float_array(array_input) is array_input


def test_as_sample_finite_vector_returns_float_array() -> None:
    """A non-empty one-dimensional input comes back as ``float64``."""
    np.testing.assert_array_equal(as_sample((1, 2)), np.array([1.0, 2.0]), strict=True)


@pytest.mark.parametrize("array_input", [[], 1.0, [[1.0, 2.0]], [1.0, np.nan], [np.inf]])
def test_as_sample_invalid_input_raises_value_error(array_input: object) -> None:
    """Empty, not one-dimensional and non-finite inputs are refused."""
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        as_sample(array_input)


def test_ruff_banned_api_flags_numpy_linalg_in_src(tmp_path: Path) -> None:
    """``np.linalg.solve`` in ``src/`` fails ruff ``banned-api``, naming the file."""
    path_module = tmp_path / "src" / "puremaths" / "probe.py"
    path_module.parent.mkdir(parents=True)
    path_module.write_text("import numpy as np\n\nX = np.linalg.solve\n", encoding="utf-8")
    dict_env = dict(os.environ)
    dict_env.pop("FORCE_COLOR", None)
    dict_env.pop("CLICOLOR_FORCE", None)
    dict_env.pop("NO_COLOR", None)
    dict_env.pop("LC_ALL", None)
    dict_env.pop("COLUMNS", None)
    dict_env.pop("TZ", None)
    cls_result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--no-cache",
            "--select",
            "TID251",
            "--config",
            str(PATH_REPO / "ruff.toml"),
            str(path_module),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=dict_env,
        check=False,
    )
    assert (
        cls_result.returncode,
        "probe.py" in cls_result.stdout,
        "`numpy.linalg` is banned" in cls_result.stdout,
    ) == (1, True, True)
