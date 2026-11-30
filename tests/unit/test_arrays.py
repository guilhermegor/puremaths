"""Accepted and rejected inputs of ``as_float_array``, plus the ruff dependency boundary."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from puremaths._internal.utils.arrays import as_float_array


PATH_REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "tuple_case",
    [
        ([1, 2, 3], [1.0, 2.0, 3.0]),
        ((1.5, 2), [1.5, 2.0]),
        (range(3), [0.0, 1.0, 2.0]),
        (np.array([1, 2], dtype=np.int64), [1.0, 2.0]),
        ([[1, 2], [3, 4]], [[1.0, 2.0], [3.0, 4.0]]),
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


def test_ruff_banned_api_flags_numpy_linalg_in_src(tmp_path: Path) -> None:
    """``np.linalg.solve`` in ``src/`` fails ruff ``banned-api``."""
    path_module = tmp_path / "src" / "puremaths" / "probe.py"
    path_module.parent.mkdir(parents=True)
    path_module.write_text("import numpy as np\n\nX = np.linalg.solve\n", encoding="utf-8")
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
        check=False,
    )
    assert "`numpy.linalg` is banned" in cls_result.stdout
