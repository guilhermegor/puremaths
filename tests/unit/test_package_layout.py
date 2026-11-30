"""A public package holds subpackages or modules, never both, so no level mixes the two."""

from pathlib import Path

import pytest


PATH_PACKAGE = Path(__file__).resolve().parents[2] / "src" / "puremaths"


def _public_packages() -> list[Path]:
    """Return ``src/puremaths`` and every public package below it, read from disk.

    A package is public when no part of its path below ``src/puremaths`` starts with ``_``.
    """
    return sorted(
        path_init.parent
        for path_init in PATH_PACKAGE.rglob("__init__.py")
        if not any(
            str_part.startswith("_")
            for str_part in path_init.parent.relative_to(PATH_PACKAGE.parent).parts
        )
    )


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
