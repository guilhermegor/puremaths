"""Every docs example runs, imports only the public API, and is included by exactly the pages."""

import ast
from pathlib import Path
import re
import runpy

import pytest


PATH_ROOT = Path(__file__).resolve().parents[2]
PATH_EXAMPLES = PATH_ROOT / "docs" / "examples"
LIST_EXAMPLES = sorted(PATH_EXAMPLES.rglob("*.py"))
STR_PROBE_EXAMPLE = "docs/examples/statistics/descriptive/central_tendency.py"
RE_INCLUDE = re.compile(r'--8<--\s+"(docs/examples/[^"<>:]+\.py)(?::[^"]*)?"')


def _example_id(path_example: Path) -> str:
    """Name a parametrized case by its path under ``docs/examples``."""
    return path_example.relative_to(PATH_EXAMPLES).as_posix()


def _imported_names(path_example: Path) -> list[str]:
    """Return every dotted name an example imports, in source order.

    ``from X import Y`` yields ``X.Y``, so a private name imported from a public package is
    seen as well as a private module path.
    """
    cls_tree = ast.parse(path_example.read_text(encoding="utf-8"))
    list_import = [
        alias.name
        for node in ast.walk(cls_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    list_from = [
        f"{node.module or ''}.{alias.name}"
        for node in ast.walk(cls_tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    return list_import + list_from


def _private_imports(path_example: Path) -> list[str]:
    """Return the imported names with a ``_private`` part (dunders like ``__future__`` pass)."""
    return [
        str_name
        for str_name in _imported_names(path_example)
        if any(
            str_part.startswith("_") and not str_part.startswith("__")
            for str_part in str_name.split(".")
        )
    ]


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
    list_private = _private_imports(path_example)
    assert list_private == [], f"{path_example.name} imports private names: {list_private}"


def test_docs_examples_private_imports_catch_a_name_imported_from_a_package(
    tmp_path: Path,
) -> None:
    """``from puremaths import _internal`` names the private module only after ``import``.

    Parameters
    ----------
    tmp_path : Path
        Holds the probe script.
    """
    path_probe = tmp_path / "probe.py"
    path_probe.write_text("from puremaths import _internal\n", encoding="utf-8")
    assert _private_imports(path_probe) == ["puremaths._internal"]


@pytest.mark.parametrize(
    ("str_line", "list_expected"),
    [
        (f'--8<-- "{STR_PROBE_EXAMPLE}"', [STR_PROBE_EXAMPLE]),
        (f'--8<-- "{STR_PROBE_EXAMPLE}:3:10"', [STR_PROBE_EXAMPLE]),
        ('--8<-- "docs/examples/<subpackage>/<module>.py"', []),
    ],
    ids=["whole-file", "line-range", "placeholder"],
)
def test_docs_examples_include_pattern_reads_real_paths_only(
    *, str_line: str, list_expected: list[str]
) -> None:
    """A line-range include names its file; a ``<placeholder>`` path quoted in prose names none.

    Parameters
    ----------
    str_line : str
        One include line as a page would write it.
    list_expected : list[str]
        The example paths the pattern must extract.
    """
    assert RE_INCLUDE.findall(str_line) == list_expected


def test_docs_examples_includes_match_files() -> None:
    """A page naming a missing example, and an example no page includes, both fail."""
    set_files = {path.relative_to(PATH_ROOT).as_posix() for path in LIST_EXAMPLES}
    assert _included_paths() == set_files
