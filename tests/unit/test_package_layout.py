"""A public package holds subpackages or modules, never both, so no level mixes the two."""

from pathlib import Path


PATH_PACKAGE = Path(__file__).resolve().parents[2] / "src" / "puremaths"


def is_public(path_entry: Path, *, path_root: Path) -> bool:
    """Return whether no part of ``path_entry`` below ``path_root`` starts with ``_`` or ``.``.

    ``__init__.py`` is judged by its folder, so pass the folder.

    Parameters
    ----------
    path_entry : Path
        A folder or module under ``path_root``.
    path_root : Path
        The top-level package directory.

    Returns
    -------
    bool
        True for a public folder or module.
    """
    return not any(
        str_part.startswith(("_", ".")) for str_part in path_entry.relative_to(path_root).parts
    )


def public_packages(path_root: Path = PATH_PACKAGE) -> list[Path]:
    """Return ``path_root`` and every public folder below it that has an ``__init__.py``.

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
        if is_public(path_init.parent, path_root=path_root)
    )


def public_modules(path_root: Path = PATH_PACKAGE) -> list[Path]:
    """Return every public module that sits in a public package below ``path_root``.

    Parameters
    ----------
    path_root : Path
        The top-level package directory.

    Returns
    -------
    list[Path]
        The module paths, sorted.
    """
    return sorted(
        path_module
        for path_package in public_packages(path_root)
        if path_package != path_root
        for path_module in path_package.glob("*.py")
        if not path_module.name.startswith("_")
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
        for path_package in public_packages(path_root)
        if _mixes_subpackages_and_modules(path_package)
    ]


def _namespace_folders(path_root: Path) -> list[str]:
    """Return the folders holding ``.py`` files, at any depth, without an ``__init__.py``.

    Such a namespace package is never scanned by the other checks.

    Parameters
    ----------
    path_root : Path
        The top-level package directory to scan.

    Returns
    -------
    list[str]
        Each offending folder's path relative to ``path_root``'s parent, sorted.
    """
    set_folders = {
        path_folder
        for path_module in path_root.rglob("*.py")
        for path_folder in path_module.parents
        if path_folder.is_relative_to(path_root)
    }
    return sorted(
        path_folder.relative_to(path_root.parent).as_posix()
        for path_folder in set_folders
        if not (path_folder / "__init__.py").is_file()
    )


def test_package_layout_every_code_folder_is_a_package() -> None:
    """No folder under ``src/puremaths`` is a namespace package."""
    assert _namespace_folders(PATH_PACKAGE) == []


def test_package_layout_planted_namespace_folder_is_reported(tmp_path: Path) -> None:
    """A folder with code, and one that only holds such a folder, are both named.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway package tree is planted.
    """
    path_root = tmp_path / "pkg"
    (path_root / "data" / "inner").mkdir(parents=True)
    (path_root / "empty").mkdir()
    (path_root / "__init__.py").touch()
    (path_root / "data" / "inner" / "module.py").touch()
    assert _namespace_folders(path_root) == ["pkg/data", "pkg/data/inner"]


def test_package_layout_public_means_no_private_part(tmp_path: Path) -> None:
    """A folder below a private one is private.

    Parameters
    ----------
    tmp_path : Path
        A throwaway package root.
    """
    assert not is_public(tmp_path / "_internal" / "utils", path_root=tmp_path)


def _package_id(path_package: Path) -> str:
    """Return the package's path under ``src``, as the discovery test compares it."""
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


def test_package_layout_holds_subpackages_or_modules_never_both() -> None:
    """No public package mixes the two; a failure lists every offending package.

    It runs ``_mixed_packages``, the same function the planted-tree test below proves names
    exactly the mixed package, so the check and its should-fail case share one code path.
    """
    assert _mixed_packages(PATH_PACKAGE) == []


def test_package_layout_discovery_reaches_nested_public_packages() -> None:
    """Discovery finds a nested package, so the layout check cannot pass on an empty scan."""
    assert "puremaths/probability/interface" in map(_package_id, public_packages())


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
