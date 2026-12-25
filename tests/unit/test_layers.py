"""A part imports only parts in lower-numbered rows of the layer table.

The rows are read from the table in ``docs/architecture.md``, so the order is stated once. A part
that has no code yet passes; a module in no row fails. ``bin/check_layer_imports.py`` cannot say
this: it names layers only below ``<package>/_internal/``.
"""

import ast
from pathlib import Path
import re

import pytest

from tests.unit.test_package_layout import PATH_PACKAGE


PATH_PAGE = Path(__file__).resolve().parents[2] / "docs" / "architecture.md"
STR_PACKAGE = "puremaths"


def _layer_rows(str_page: str) -> dict[str, int]:
    """Return ``{part: row number}`` from the ``## Layers`` table of the architecture page."""
    assert "\n## Layers\n" in str_page, "docs/architecture.md has no '## Layers' heading"
    str_section = str_page.split("\n## Layers\n", 1)[1].split("\n## ", 1)[0]
    return {
        str_part: int(cls_row.group(1))
        for cls_row in re.finditer(r"^\| *(\d+) *\|([^|]+)\|", str_section, re.MULTILINE)
        for str_part in re.findall(r"`([\w.]+)`", cls_row.group(2))
    }


DICT_ROWS = {"_internal": -1, **_layer_rows(PATH_PAGE.read_text(encoding="utf-8"))}


def _part_of(str_name: str) -> str | None:
    """Return the listed part holding the dotted name (below the package), or ``None``."""
    list_hits = [
        str_part
        for str_part in DICT_ROWS
        if str_name == str_part or str_name.startswith(f"{str_part}.")
    ]
    return max(list_hits, key=len, default=None)


def _is_above_the_rows(str_name: str) -> bool:
    """Return whether the name is the package itself or a package split across several rows."""
    return not str_name or any(str_part.startswith(f"{str_name}.") for str_part in DICT_ROWS)


def _from_names(cls_node: ast.ImportFrom, *, list_package: list[str]) -> list[str]:
    """Return the dotted names a ``from`` import reaches, relative ones resolved."""
    list_base = list_package[: len(list_package) - cls_node.level + 1] if cls_node.level else []
    str_module = ".".join([*list_base, *filter(None, [cls_node.module])])
    return [f"{str_module}.{cls_alias.name}" for cls_alias in cls_node.names]


DICT_IMPORTED_NAMES = {
    ast.Import: lambda cls_node, list_package: [cls_alias.name for cls_alias in cls_node.names],
    ast.ImportFrom: lambda cls_node, list_package: _from_names(
        cls_node, list_package=list_package
    ),
}


def _imported_parts(path_module: Path, *, list_package: list[str]) -> list[str]:
    """Return what the module imports from the package, once each.

    A target inside a listed part is named by the part; any other keeps its own dotted name,
    so nothing from the package is skipped.
    """
    return list(
        dict.fromkeys(
            _part_of(str_below) or str_below
            for cls_node in ast.walk(ast.parse(path_module.read_text(encoding="utf-8")))
            if type(cls_node) in DICT_IMPORTED_NAMES
            for str_target in DICT_IMPORTED_NAMES[type(cls_node)](cls_node, list_package)
            if str_target.split(".")[0] == STR_PACKAGE
            for str_below in [
                str_target.removesuffix(".*").removeprefix(STR_PACKAGE).removeprefix(".")
            ]
        )
    )


def _module_problems(path_module: Path, *, path_root: Path) -> list[str]:
    """Return what is wrong with one module: no row, or an import from its row or a later one."""
    tuple_parts = path_module.relative_to(path_root).with_suffix("").parts
    bool_init = tuple_parts[-1] == "__init__"
    str_name = ".".join(tuple_parts[:-1] if bool_init else tuple_parts)
    str_part = _part_of(str_name)
    int_row = DICT_ROWS.get(str_part, 0 if bool_init and _is_above_the_rows(str_name) else None)
    str_shown = path_module.relative_to(path_root).as_posix()
    list_package = [STR_PACKAGE, *tuple_parts[:-1]]
    return (
        [f"{str_shown} is in no row of the layer table"]
        if int_row is None
        else [
            f"{str_shown} must not import {str_target or STR_PACKAGE}"
            for str_target in _imported_parts(path_module, list_package=list_package)
            if str_target != str_part and DICT_ROWS.get(str_target, int_row) >= int_row
        ]
    )


def _layer_problems(path_root: Path) -> list[str]:
    """Return every layer problem of the modules under ``path_root``."""
    return [
        str_problem
        for path_module in sorted(path_root.rglob("*.py"))
        for str_problem in _module_problems(path_module, path_root=path_root)
    ]


def _plant(path_root: Path, *, str_module: str, str_source: str = "") -> None:
    """Write one module of a throwaway package tree."""
    path_module = path_root / str_module
    path_module.parent.mkdir(parents=True, exist_ok=True)
    path_module.write_text(str_source, encoding="utf-8")


def test_layers_hold_in_the_package() -> None:
    """No module imports its own row or a later one, and every module is in a row."""
    assert _layer_problems(PATH_PACKAGE) == []


def test_layers_are_read_from_the_architecture_page() -> None:
    """Every part of the table is read, so a skipped row cannot go unnoticed."""
    assert set(DICT_ROWS) == {
        "_internal",
        "linear_algebra",
        "special",
        "numerical",
        "probability",
        "statistics.descriptive",
        "metrics",
        "regression",
        "statistics.estimation",
        "statistics.inference",
    }


@pytest.mark.parametrize(
    ("str_module", "str_source"),
    [
        ("numerical/a.py", "from puremaths.probability.interface import Distribution\n"),
        ("numerical/a.py", "from puremaths.special import gamma_beta\n"),
        ("numerical/a.py", "from ..statistics import inference\n"),
        ("numerical/a.py", "import puremaths.regression.linear\n"),
        ("statistics/descriptive/a.py", "from puremaths.statistics import estimation\n"),
        ("_internal/a.py", "from puremaths.linear_algebra import core\n"),
        ("statistics/__init__.py", "from puremaths.statistics import descriptive\n"),
        ("numerical/a.py", "from puremaths import statistics\n"),
        ("numerical/a.py", "import puremaths.statistics\n"),
        ("numerical/a.py", "from puremaths.statistics import *\n"),
        ("numerical/a.py", "from .. import statistics\n"),
        ("statistics/inference/a.py", "from puremaths import statistics\n"),
        ("numerical/a.py", "from puremaths.special import gamma, beta\n"),
        ("numerical/a.py", "import puremaths\n"),
        ("numerical/a.py", "from puremaths import *\n"),
        ("numerical/a.py", "from .. import *\n"),
        ("numerical/a.py", "from puremaths.statistics import some_name\n"),
        ("numerical/a.py", "from puremaths import some_name\n"),
    ],
)
def test_layers_reject_an_import_that_points_the_wrong_way(
    tmp_path: Path, *, str_module: str, str_source: str
) -> None:
    """Each planted import reaches its own row or a later one, and is reported.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    str_module : str
        The planted module's path.
    str_source : str
        Its import statement.
    """
    _plant(tmp_path, str_module=str_module, str_source=str_source)
    assert len(_layer_problems(tmp_path)) == 1


@pytest.mark.parametrize(
    "str_module", ["optimisation/a.py", "statistics/bayesian/a.py", "statistics/a.py", "a.py"]
)
def test_layers_reject_a_module_in_no_row(tmp_path: Path, *, str_module: str) -> None:
    """A new part that the table does not list fails, even with no import.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    str_module : str
        The planted module's path.
    """
    _plant(tmp_path, str_module=str_module)
    assert _layer_problems(tmp_path) == [f"{str_module} is in no row of the layer table"]


def test_layers_allow_a_split_parent_to_import_internal(tmp_path: Path) -> None:
    """``_internal`` is support code, so a package ``__init__.py`` above the rows may use it.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    """
    _plant(
        tmp_path,
        str_module="statistics/__init__.py",
        str_source="from puremaths._internal.utils import arrays\n",
    )
    assert _layer_problems(tmp_path) == []


def test_layers_allow_lower_rows_and_the_own_part(tmp_path: Path) -> None:
    """A later part may import earlier ones, its own modules and ``_internal``.

    Parameters
    ----------
    tmp_path : Path
        Where the throwaway tree is planted.
    """
    _plant(
        tmp_path,
        str_module="statistics/inference/a.py",
        str_source=(
            "from puremaths._internal.utils import arrays\n"
            "from puremaths.regression import linear\n"
            "from puremaths.statistics.estimation import fit\n"
            "from . import b\n"
        ),
    )
    assert _layer_problems(tmp_path) == []
