"""Every module page carries the five sections of the page contract, in order."""

from pathlib import Path
import re

import pytest
import yaml

from tests.unit.test_package_layout import PATH_PACKAGE, public_modules, public_packages


PATH_ROOT = Path(__file__).resolve().parents[2]
PATH_DOCS = PATH_ROOT / "docs"
TUPLE_SECTIONS = ("Theory", "From formula to code", "Usage", "Use cases", "API reference")


def _public_subpackages() -> list[Path]:
    """Return the top-level public subpackages of ``src/puremaths``, read from disk."""
    return [path for path in public_packages() if path.parent == PATH_PACKAGE]


def _module_pages() -> list[Path]:
    """Return every ``docs/<sub>/**/<name>.md`` page of a public subpackage, at any depth.

    The subpackages are read from ``src/puremaths``, never listed, so a new one is covered the
    day its directory exists; ``index.md`` pages are folder overviews, not module pages.
    """
    return sorted(
        path_page
        for path_sub in _public_subpackages()
        for path_page in (PATH_DOCS / path_sub.name).rglob("*.md")
        if path_page.name != "index.md"
    )


def _page_id(path_page: Path) -> str:
    """Name a parametrized case by its path under ``docs``."""
    return path_page.relative_to(PATH_ROOT / "docs").as_posix()


def _contract_sections(path_page: Path) -> list[str]:
    """Return the page's ``## `` headings that belong to the contract, in page order."""
    list_headings = [
        str_line.removeprefix("## ").strip()
        for str_line in path_page.read_text(encoding="utf-8").splitlines()
        if str_line.startswith("## ")
    ]
    return [str_heading for str_heading in list_headings if str_heading in TUPLE_SECTIONS]


def _module_id(path_module: Path) -> str:
    """Name a parametrized case by its path under ``src/puremaths``."""
    return path_module.relative_to(PATH_PACKAGE).as_posix()


def _api_directive(path_module: Path) -> str:
    """Return the mkdocstrings line that renders ``path_module``'s API reference."""
    str_dotted = ".".join(path_module.relative_to(PATH_PACKAGE).with_suffix("").parts)
    return f"::: puremaths.{str_dotted}"


def _page_lines(path_module: Path) -> list[str]:
    """Return the stripped lines of the module's page, which mirrors its path under ``docs/``.

    ``src/puremaths/a/b/m.py`` is documented by ``docs/a/b/m.md``; a missing page raises.
    """
    path_page = PATH_DOCS / path_module.relative_to(PATH_PACKAGE).with_suffix(".md")
    return [str_line.strip() for str_line in path_page.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("path_module", public_modules(), ids=_module_id)
def test_docs_module_pages_render_the_api_of_an_existing_module(path_module: Path) -> None:
    """Once a module exists, its page carries the ``:::`` line, so the API is generated.

    A missing page fails too, with ``FileNotFoundError`` naming it.

    Parameters
    ----------
    path_module : Path
        One public module under ``src/puremaths/<subpackage>/``.
    """
    assert _api_directive(path_module) in _page_lines(path_module), _module_id(path_module)


@pytest.mark.parametrize("path_page", _module_pages(), ids=_page_id)
def test_docs_module_pages_have_sections_in_order(path_page: Path) -> None:
    """A page that drops or reorders a section fails, naming the page.

    Parameters
    ----------
    path_page : Path
        One module page under ``docs/<subpackage>/``.
    """
    assert _contract_sections(path_page) == list(TUPLE_SECTIONS), path_page.name


RE_PLANNED = re.compile(r"^_This page is written with #\d+\._$", re.MULTILINE)


def _nav_pages(object_nav: object) -> set[str]:
    """Return every page path registered anywhere in a ``nav`` value."""
    fn_children = {dict: dict.values, list: iter}.get(type(object_nav))
    return (
        {str(object_nav)}
        if fn_children is None
        else {str_page for child in fn_children(object_nav) for str_page in _nav_pages(child)}
    )


def _pages_missing_from_nav(list_pages: list[str], *, str_config: str) -> list[str]:
    """Return the pages that ``mkdocs.yml`` text does not list under ``nav:``."""
    set_nav = _nav_pages(yaml.safe_load(str_config)["nav"])
    return [str_page for str_page in list_pages if str_page not in set_nav]


def _pages_without_module(path_docs: Path, *, path_package: Path) -> list[str]:
    """Return module pages with no module, in subpackages that already have code.

    A page that says ``_This page is written with #N._`` is planned, not orphaned; once its
    module exists, the ``:::`` test above makes the placeholder fail.
    """
    set_modules = {
        path.relative_to(path_package).with_suffix("") for path in public_modules(path_package)
    }
    set_with_code = {path.parts[0] for path in set_modules}
    return sorted(
        path_page.relative_to(path_docs).as_posix()
        for str_sub in set_with_code
        for path_page in (path_docs / str_sub).rglob("*.md")
        if path_page.name != "index.md"
        and path_page.relative_to(path_docs).with_suffix("") not in set_modules
        and not RE_PLANNED.search(path_page.read_text(encoding="utf-8"))
    )


def test_docs_module_pages_are_all_in_nav() -> None:
    """``mkdocs build --strict`` only reports a page missing from ``nav:`` as INFO."""
    list_pages = [_page_id(path_page) for path_page in _module_pages()]
    str_config = (PATH_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert _pages_missing_from_nav(list_pages, str_config=str_config) == []


def test_docs_module_pages_missing_from_nav_is_reported() -> None:
    """A page that ``nav:`` leaves out is named, however deep the listed ones sit."""
    str_config = "nav:\n  - Modules:\n      - A: special/a.md\n"
    list_pages = ["special/a.md", "special/b.md"]
    assert _pages_missing_from_nav(list_pages, str_config=str_config) == ["special/b.md"]


def test_docs_module_pages_each_have_a_module() -> None:
    """In a subpackage that has code, every page has its module or is marked as planned.

    A subpackage that loses its last module is no longer scanned.
    """
    assert _pages_without_module(PATH_DOCS, path_package=PATH_PACKAGE) == []


def _plant_file(path_file: Path, *, str_content: str) -> None:
    """Write one file of a throwaway tree, creating its folders."""
    path_file.parent.mkdir(parents=True, exist_ok=True)
    path_file.write_text(str_content, encoding="utf-8")


def test_docs_module_pages_orphan_page_is_reported(tmp_path: Path) -> None:
    """A page with no module is named; a planned page and a code-less subpackage are not.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway package and docs are planted.
    """
    path_package, path_docs = tmp_path / "pkg", tmp_path / "docs"
    dict_files = {
        "pkg/__init__.py": "",
        "pkg/special/__init__.py": "",
        "pkg/special/kept.py": "",
        "pkg/linear_algebra/__init__.py": "",
        "docs/special/kept.md": "",
        "docs/special/orphan.md": "",
        "docs/special/planned.md": "_This page is written with #9._\n",
        "docs/linear_algebra/core.md": "",
    }
    [
        _plant_file(tmp_path / str_path, str_content=str_content)
        for str_path, str_content in dict_files.items()
    ]
    assert _pages_without_module(path_docs, path_package=path_package) == ["special/orphan.md"]
