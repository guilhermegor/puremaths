"""No folder under ``tests/`` takes a standard-library module's name.

pytest puts test folders on ``sys.path``, so ``tests/unit/statistics/`` would shadow
``statistics``.
"""

from pathlib import Path
import sys


PATH_TESTS = Path(__file__).resolve().parents[1]


def _stdlib_named_folders(path_root: Path) -> list[str]:
    """Return the folders below ``path_root`` named after a standard-library module."""
    return sorted(
        path_folder.relative_to(path_root).as_posix()
        for path_folder in path_root.rglob("*")
        if path_folder.is_dir()
        and path_folder.name != "__pycache__"
        and path_folder.name in sys.stdlib_module_names
    )


def test_tests_layout_takes_no_stdlib_name() -> None:
    """The real test tree shadows nothing."""
    assert _stdlib_named_folders(PATH_TESTS) == []


def test_tests_layout_planted_stdlib_name_is_reported(tmp_path: Path) -> None:
    """A planted ``statistics`` folder is named; ``test_statistics`` is not.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    """
    (tmp_path / "unit" / "statistics").mkdir(parents=True)
    (tmp_path / "unit" / "test_statistics").mkdir()
    assert _stdlib_named_folders(tmp_path) == ["unit/statistics"]
