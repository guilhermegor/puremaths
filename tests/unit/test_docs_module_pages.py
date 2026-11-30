"""Every module page carries the five sections of the page contract, in order."""

from pathlib import Path

import pytest


PATH_ROOT = Path(__file__).resolve().parents[2]
TUPLE_SECTIONS = ("Theory", "From formula to code", "Usage", "Use cases", "API reference")


def _module_pages() -> list[Path]:
    """Return ``docs/<sub>/<name>.md`` for every public subpackage ``<sub>`` under ``src/``.

    The subpackages are read from ``src/puremaths``, never listed, so a new one is covered the
    day its directory exists.
    """
    list_subpackages = [
        path.name
        for path in (PATH_ROOT / "src" / "puremaths").iterdir()
        if path.is_dir() and not path.name.startswith(("_", "."))
    ]
    return sorted(
        path_page
        for str_sub in list_subpackages
        for path_page in (PATH_ROOT / "docs" / str_sub).glob("*.md")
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
    """Return ``src/puremaths/<sub>/<module>.py`` for every public module of a public subpackage.

    Read from ``src/``, never listed, so a module is covered the day its file exists.
    """
    return sorted(
        path_module
        for path_sub in (PATH_ROOT / "src" / "puremaths").iterdir()
        if path_sub.is_dir() and not path_sub.name.startswith(("_", "."))
        for path_module in path_sub.glob("*.py")
        if not path_module.name.startswith("_")
    )


def _module_id(path_module: Path) -> str:
    """Name a parametrized case by its path under ``src/puremaths``."""
    return path_module.relative_to(PATH_ROOT / "src" / "puremaths").as_posix()


def _api_directive(path_module: Path) -> str:
    """Return the mkdocstrings line that renders ``path_module``'s API reference."""
    return f"::: puremaths.{path_module.parent.name}.{path_module.stem}"


def _page_lines(path_module: Path) -> list[str]:
    """Return the stripped lines of ``docs/<sub>/<module>.md`` (raises if the page is missing)."""
    path_page = PATH_ROOT / "docs" / path_module.parent.name / f"{path_module.stem}.md"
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
