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


@pytest.mark.parametrize("path_page", _module_pages(), ids=_page_id)
def test_docs_module_pages_have_sections_in_order(path_page: Path) -> None:
    """A page that drops or reorders a section fails, naming the page.

    Parameters
    ----------
    path_page : Path
        One module page under ``docs/<subpackage>/``.
    """
    assert _contract_sections(path_page) == list(TUPLE_SECTIONS), path_page.name
