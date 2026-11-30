"""Every docs example runs, imports only the public API, and is included by exactly the pages."""

import ast
from pathlib import Path
import re
import runpy

import pytest


PATH_ROOT = Path(__file__).resolve().parents[2]
PATH_EXAMPLES = PATH_ROOT / "docs" / "examples"
LIST_EXAMPLES = sorted(PATH_EXAMPLES.rglob("*.py"))
RE_INCLUDE = re.compile(r'--8<--\s+"(docs/examples/[^"]+\.py)"')


def _example_id(path_example: Path) -> str:
    """Name a parametrized case by its path under ``docs/examples``."""
    return path_example.relative_to(PATH_EXAMPLES).as_posix()


def _imported_modules(path_example: Path) -> list[str]:
    """Return every module name an example imports, in source order."""
    cls_tree = ast.parse(path_example.read_text(encoding="utf-8"))
    list_import = [
        alias.name
        for node in ast.walk(cls_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    list_from = [
        node.module or "" for node in ast.walk(cls_tree) if isinstance(node, ast.ImportFrom)
    ]
    return list_import + list_from


def _included_paths() -> set[str]:
    """Return every example path a published page pulls in with ``--8<--``.

    ``docs/_template`` is skipped: its include names a placeholder path, not a file.
    """
    return {
        str_match
        for path_page in (PATH_ROOT / "docs").rglob("*.md")
        if "_template" not in path_page.parts
        for str_match in RE_INCLUDE.findall(path_page.read_text(encoding="utf-8"))
    }


@pytest.mark.parametrize("path_example", LIST_EXAMPLES, ids=_example_id)
def test_docs_examples_run_to_completion(path_example: Path) -> None:
    """An example's own ``assert`` lines hold, so the script reaches its end.

    Parameters
    ----------
    path_example : Path
        One script under ``docs/examples``.
    """
    assert runpy.run_path(str(path_example), run_name="__main__")["__name__"] == "__main__"


@pytest.mark.parametrize("path_example", LIST_EXAMPLES, ids=_example_id)
def test_docs_examples_import_only_public_api(path_example: Path) -> None:
    """Readers copy examples, so none may reach into ``_internal``.

    Parameters
    ----------
    path_example : Path
        One script under ``docs/examples``.
    """
    list_private = [
        str_name for str_name in _imported_modules(path_example) if "._internal" in str_name
    ]
    assert list_private == [], f"{path_example.name} imports private modules: {list_private}"


def test_docs_examples_includes_match_files() -> None:
    """A page naming a missing example, and an example no page includes, both fail."""
    set_files = {path.relative_to(PATH_ROOT).as_posix() for path in LIST_EXAMPLES}
    assert _included_paths() == set_files
