# Module documentation pages

Status: approved
Owner: guilhermegor
Created: 2026-11-30

## Objective

Every public module gets a docs page that works as study and review material, not only as an
API reference: theory and formulas, what is needed to understand the implementation, how to use
the library, and where the method matters in practice. puremaths is a study package (the owner
writes the algorithms by hand to learn them), and these pages are where that learning is kept.

## User Stories

- US-001: As the owner reviewing a module months later, I want the theory and key formulas on its
  page, so that I can recover the reasoning without re-deriving it.
- US-002: As a reader of the source, I want the page to explain what the code does that the
  formula does not (algorithm, complexity, stability, edge cases), so that the implementation
  reads clearly.
- US-003: As a library user, I want runnable examples and real use cases, including which method
  to choose, so that the importance of each function is clear.

## Acceptance Criteria

- AC-001 (US-001): Given any module page, when it renders, then it has the sections Theory,
  From formula to code, Usage, Use cases and API reference, in that order.
- AC-002 (US-001): Given a formula written as `$...$` or `$$...$$`, when the site builds, then it
  renders as typeset maths (MathJax), not raw text.
- AC-003 (US-002): Given the *From formula to code* section, when read, then it states the
  algorithm choice and its time/space complexity.
- AC-004 (US-003): Given an example on a page, when CI runs, then its file under `docs/examples/`
  executes under pytest and its `assert` lines hold; a broken example fails CI.
- AC-005 (US-003): Given a module that offers alternative methods, when its *Use cases* section is
  read, then it ends with a short *When to use which* table.
- AC-006 (US-003): Given the API reference section, when the site builds, then it is generated
  from the module's docstrings by `mkdocstrings`, never typed by hand.

## Approaches

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| **A** | Markdown page per module; examples are `.py` files run by pytest and included with `pymdownx.snippets`; API via `mkdocstrings` | Three artefacts per module (code, page, example) | **Chosen by the owner (2026-11-30)** |
| B | Jupyter notebooks (`mkdocs-jupyter`) | Heavy build deps, JSON diffs the reviewer cannot read, re-execution per build | Rejected: against a lean package |
| C | Everything in docstrings (`Notes`), rendered by `mkdocstrings` | Module-level theory fits no single function; docstrings balloon | Rejected for theory; kept for the reference |

Decided by the owner: approach A; pages in English (puremaths is 100% en-US); "when to use which"
is a table inside *Use cases*, not its own section; method names follow SciPy (`pdf`, `pmf`,
`cdf`, `ppf`, `sf`, `isf`, `rvs`, …).

## Assumptions

My calls, all accepted by the owner on 2026-11-30.

- ASM-001: Page path `docs/<subpackage>/<module>.md`, one nav section per subpackage under a
  top-level **Modules** tab, with `docs/<subpackage>/index.md` as the subpackage overview.
- ASM-002: The template lives in `docs/_template/module.md` (excluded from the build) and the
  layout rule in `docs/AGENTS.md`, so every agent follows it.
- ASM-003: Maths via `pymdownx.arithmatex` (`generic: true`) plus MathJax 3 from a pinned CDN URL
  in `extra_javascript`. The owner's dependency rule (2026-11-30) bans libraries that do the maths
  or wrap its objects, not docs tooling, so any docs-side Python package goes in the `docs`
  group. Arithmatex is already there (`pymdown-extensions`); MathJax itself is JavaScript run in
  the reader's browser, which no `pyproject.toml` group can install, so it stays a pinned URL.
- ASM-004: Examples are plain scripts with no functions, at
  `docs/examples/<subpackage>/<module>.py`. Expected values are `assert` lines, so the reader sees
  the result and CI checks it (a value in a comment could drift). One parametrized test,
  `tests/unit/test_docs_examples.py`, runs every file under `docs/examples/` with `runpy`. The page
  includes the file with `--8<-- "docs/examples/<subpackage>/<module>.py"`.
- ASM-005: `mkdocstrings[python]` joins the docs dependency group and renders every reference
  (each module page ends in its `:::` line). `docs/api/reference.md` stays as the index of public
  names, because `bin/check_docs_drift.py` requires every `__all__` name to appear there, and it
  ends in `::: puremaths`. That index is the only hand-kept list; the reference itself is
  generated. (Changed during execution; the plan's Task 4 records the same ruling.)
- ASM-006: Derivations go only as deep as needed to explain the formula, cite the source (e.g.
  Costa Neto & Cymbalista, eq. 5.13) and flag known errata.
- ASM-007: Wiring is serialized. The prep commit before wave 1 adds the extensions, the template,
  the example-runner test, the subpackage directories, and a stub page plus nav entry per wave-1
  module (#41 `prob/distribution`, #10 `special/gamma_beta`, #12 `numerical/interpolation`,
  #13 `numerical/root_finding`, #17 `linalg/core`, #20 `stats/descriptive`), so no subagent edits
  `mkdocs.yml`. Later waves get their stubs the same way.

## Out of Scope

- Notebooks, plots and interactive widgets. Static images can be added later without changing the
  layout.
- Pages that restate docstrings, and prose examples that nothing executes.

## Notes

- Wave 1 dispatch (#41, #10, #12, #13, #17, #20) waits on this spec and on puremaths#40.
- Exact prose, derivation depth and the choice of use cases are left to each module's builder.
