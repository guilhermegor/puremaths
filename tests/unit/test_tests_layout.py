"""Nothing under ``tests/`` takes a standard-library module's name.

pytest puts test folders on ``sys.path``, so ``tests/unit/statistics/`` would shadow
``statistics``.
"""

from pathlib import Path
import sys


PATH_TESTS = Path(__file__).resolve().parents[1]


def _stdlib_named_entries(path_root: Path) -> list[str]:
    """Return the folders and modules below ``path_root`` named after a stdlib module."""
    return sorted(
        path_entry.relative_to(path_root).as_posix()
        for path_entry in path_root.rglob("*")
        if (path_entry.is_dir() or path_entry.suffix == ".py")
        and path_entry.stem in sys.stdlib_module_names
    )


def test_tests_layout_takes_no_stdlib_name() -> None:
    """The real test tree shadows nothing."""
    assert _stdlib_named_entries(PATH_TESTS) == []


def test_tests_layout_planted_stdlib_name_is_reported(tmp_path: Path) -> None:
    """A planted ``statistics`` folder and module are named; ``test_statistics`` is not.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    """
    (tmp_path / "unit" / "statistics").mkdir(parents=True)
    (tmp_path / "unit" / "test_statistics").mkdir()
    (tmp_path / "unit" / "math.py").touch()
    assert _stdlib_named_entries(tmp_path) == ["unit/math.py", "unit/statistics"]
