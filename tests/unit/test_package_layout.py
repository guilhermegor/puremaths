"""A public package holds subpackages or modules, never both, so no level mixes the two."""

from pathlib import Path

import pytest


PATH_PACKAGE = Path(__file__).resolve().parents[2] / "src" / "puremaths"


def _public_packages(path_root: Path = PATH_PACKAGE) -> list[Path]:
    """Return ``path_root`` and every public package below it, read from disk.

    A package is public when no part of its path below ``path_root``'s parent starts with ``_``.

    Parameters
    ----------
    path_root : Path
        The top-level package directory; ``src/puremaths`` unless a test plants a tree.

    Returns
    -------
    list[Path]
        The public package directories, sorted.
    """
    return sorted(
        path_init.parent
        for path_init in path_root.rglob("__init__.py")
        if not any(
            str_part.startswith("_")
            for str_part in path_init.parent.relative_to(path_root.parent).parts
        )
    )


def _mixed_packages(path_root: Path) -> list[str]:
    """Return the public packages under ``path_root`` that mix subpackages and modules.

    Parameters
    ----------
    path_root : Path
        The top-level package directory to scan.

    Returns
    -------
    list[str]
        Each offending package's path relative to ``path_root``'s parent, sorted.
    """
    return [
        path_package.relative_to(path_root.parent).as_posix()
        for path_package in _public_packages(path_root)
        if _mixes_subpackages_and_modules(path_package)
    ]


def _package_id(path_package: Path) -> str:
    """Name a parametrized case by its path under ``src``."""
    return path_package.relative_to(PATH_PACKAGE.parent).as_posix()


def _mixes_subpackages_and_modules(path_package: Path) -> bool:
    """Return whether ``path_package`` holds both a subpackage and a module besides ``__init__``.

    Parameters
    ----------
    path_package : Path
        A directory holding an ``__init__.py``.

    Returns
    -------
    bool
        True when the directory has a child package and a ``.py`` file other than
        ``__init__.py``.
    """
    bool_has_subpackage = any(
        (path_child / "__init__.py").is_file() for path_child in path_package.iterdir()
    )
    bool_has_module = any(
        path_child.name != "__init__.py" for path_child in path_package.glob("*.py")
    )
    return bool_has_subpackage and bool_has_module


@pytest.mark.parametrize("path_package", _public_packages(), ids=_package_id)
def test_package_layout_holds_subpackages_or_modules_never_both(path_package: Path) -> None:
    """A public package that gains a module beside a subpackage fails, naming the package.

    Parameters
    ----------
    path_package : Path
        One public package under ``src/puremaths``, the root included.
    """
    assert not _mixes_subpackages_and_modules(path_package), _package_id(path_package)


def test_package_layout_discovery_reaches_nested_public_packages() -> None:
    """Discovery finds a nested package, so the parametrized check cannot pass on zero cases."""
    assert "puremaths/probability/interface" in map(_package_id, _public_packages())


def test_package_layout_planted_tree_names_only_the_mixed_public_package(tmp_path: Path) -> None:
    """Discovery plus detection on a planted tree names the mixed package and nothing else.

    ``pkg/stats`` holds ``descriptive.py`` beside ``inference/``; ``pkg/_private`` mixes too
    but is private, so it is skipped; ``pkg`` itself holds only folders.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway package tree is planted.
    """
    path_root = tmp_path / "pkg"
    (path_root / "stats" / "inference").mkdir(parents=True)
    (path_root / "_private" / "sub").mkdir(parents=True)
    (path_root / "__init__.py").touch()
    (path_root / "stats" / "__init__.py").touch()
    (path_root / "stats" / "inference" / "__init__.py").touch()
    (path_root / "_private" / "__init__.py").touch()
    (path_root / "_private" / "sub" / "__init__.py").touch()
    (path_root / "stats" / "descriptive.py").touch()
    (path_root / "_private" / "helpers.py").touch()
    assert _mixed_packages(path_root) == ["pkg/stats"]


def test_package_layout_mixed_package_is_detected(tmp_path: Path) -> None:
    """The check fires on a package holding ``descriptive.py`` beside ``inference/``.

    Parameters
    ----------
    tmp_path : Path
        A throwaway package root.
    """
    (tmp_path / "__init__.py").touch()
    (tmp_path / "descriptive.py").touch()
    (tmp_path / "inference").mkdir()
    (tmp_path / "inference" / "__init__.py").touch()
    assert _mixes_subpackages_and_modules(tmp_path)
