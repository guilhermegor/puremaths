"""Every module page carries the five sections of the page contract, in order."""

from pathlib import Path

import pytest


PATH_ROOT = Path(__file__).resolve().parents[2]
PATH_PACKAGE = PATH_ROOT / "src" / "puremaths"
PATH_DOCS = PATH_ROOT / "docs"
TUPLE_SECTIONS = ("Theory", "From formula to code", "Usage", "Use cases", "API reference")


def _public_subpackages() -> list[Path]:
    """Return the top-level public subpackages of ``src/puremaths``, read from disk."""
    return [
        path
        for path in PATH_PACKAGE.iterdir()
        if path.is_dir() and not path.name.startswith(("_", "."))
    ]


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


def _public_modules() -> list[Path]:
    """Return every public module of a public subpackage, at any depth.

    Read from ``src/``, never listed, so a module is covered the day its file exists. A module
    is public when no part of its path below ``src/puremaths`` starts with ``_``.
    """
    return sorted(
        path_module
        for path_sub in _public_subpackages()
        for path_module in path_sub.rglob("*.py")
        if not any(
            str_part.startswith("_") for str_part in path_module.relative_to(PATH_PACKAGE).parts
        )
    )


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


@pytest.mark.parametrize("path_module", _public_modules(), ids=_module_id)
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
