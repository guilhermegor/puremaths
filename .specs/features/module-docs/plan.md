# Module documentation pages — prep commit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire everything a module page needs (subpackages, page contract, maths rendering, executed examples, generated API reference) so each wave-1 subagent only fills in its own page, example and docstrings.

**Architecture:** One Markdown page per module under `docs/<subpackage>/<module>.md`, held to a fixed five-section contract by a unit test. Examples are plain scripts under `docs/examples/`, run by pytest and pulled into the page with `pymdownx.snippets`. Maths is `pymdownx.arithmatex` + MathJax 3; the API reference is `mkdocstrings`.

**Tech Stack:** MkDocs Material, pymdown-extensions (already in the `docs` group), MathJax 3.2.2 (browser JS, pinned CDN URL), mkdocstrings[python], pytest + `runpy`.

**Spec:** `.specs/features/module-docs/design.md` (approved 2026-11-30).

**Branch:** `docs/module-docs-design`, rebased onto `origin/main` after puremaths#40 merges. Design, plan and prep ship in one PR.

## Global Constraints

- Every versioned artefact is en-US.
- No new runtime dependency. Docs tooling goes in `[tool.poetry.group.docs.dependencies]`.
- MathJax is pinned: `https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js`.
- `mkdocs build --strict` stays green. `nav:` stays at or below 8 top-level entries (`bin/check_docs_gap.py`); this plan takes it from 4 to 5.
- Unit tests: pytest functions, one assertion site each (`bin/check_one_assert.py`), type-prefixed names (`path_`, `list_`, `str_`, …), line length 99.
- Module page sections, in order: `## Theory`, `## From formula to code`, `## Usage`, `## Use cases`, `## API reference`.
- No page may cite a `puremaths.<x>` import path or a `::: puremaths.<x>` directive for a module that does not exist yet (`bin/check_docs_code_refs.py`, `--strict` build).
- Wave-1 pages: `prob/distribution` (#41), `special/gamma_beta` (#10), `numerical/interpolation` (#12), `numerical/root_finding` (#13), `linalg/core` (#17), `stats/descriptive` (#20). Before you create them, check that each issue's `Location:` line still names this path.

## Review Focus

1. **A page includes an example path that does not exist (typo, rename).** Expected: CI fails and names the path. This is pinned by `test_docs_examples_includes_match_files` (Task 1).
2. **An example file that no page includes.** Expected: CI fails; an unread example is dead weight. This is pinned by the same test.
3. **No example files at all.** This is the state right after the prep commit. The parametrized runner then collects nothing and would look green. Expected: the consistency test still runs, so the suite never passes vacuously. Covered by Task 1: the include test is not parametrized.
4. **An example imports `puremaths._internal`.** Expected: CI fails, because readers copy examples. This is pinned by `test_docs_examples_import_only_public_api` (Task 1).
5. **A module page drops or reorders a section.** Expected: CI fails and names the page. This is pinned by `test_docs_module_pages_have_sections_in_order` (Task 2).

---

### Task 1: Executed examples

**Files:**
- Create: `docs/examples/.gitkeep`
- Create: `tests/unit/test_docs_examples.py`
- Modify: `ruff.toml` (`[lint.per-file-ignores]`)
- Modify: `mkdocs.yml` (`exclude_docs`)

**Interfaces:**
- Produces: the example convention. Each example is a script at `docs/examples/<subpackage>/<module>.py` with a module docstring, no functions, public-API imports only, and expected values written as `assert` lines. A page includes it with `--8<-- "docs/examples/<subpackage>/<module>.py"` inside a fenced `python` block.

- [ ] **Step 1: Write the tests.** Module-level `PATH_ROOT = Path(__file__).resolve().parents[2]` and `PATH_EXAMPLES = PATH_ROOT / "docs" / "examples"`.
  - `test_docs_examples_run_to_completion(path_example)`: parametrized over `sorted(PATH_EXAMPLES.rglob("*.py"))` with `ids=` the path relative to `PATH_EXAMPLES`. Body: `assert runpy.run_path(str(path_example), run_name="__main__")["__name__"] == "__main__"`.
  - `test_docs_examples_import_only_public_api(path_example)`: same parametrization. Parse the file with `ast`, collect every `Import`/`ImportFrom` module name, and assert that no name contains `"._internal"`, giving the offending list in the message.
  - `test_docs_examples_includes_match_files()`: not parametrized. Collect the set of paths named in every `--8<-- "docs/examples/…"` line across `docs/**/*.md` with `re.compile(r'--8<--\s+"(docs/examples/[^"<>:]+\.py)(?::[^"]*)?"')` (as shipped: it also reads `:start:end` line-range includes and skips `<placeholder>` paths), and the set of `docs/examples/**/*.py` files relative to `PATH_ROOT`. Assert the two sets are equal, so a missing file and an orphan file both fail.
- [ ] **Step 2: Run them.** `poetry run pytest tests/unit/test_docs_examples.py -v`. Expected: the include test PASSES (both sets are empty) and the parametrized tests report `SKIPPED [got empty parameter set]`. Then add a throwaway page line naming a missing file, confirm the include test FAILS and names it, and remove the line.
- [ ] **Step 3: Lint scope.** In `ruff.toml`, add `"docs/examples/**/*.py" = ["S101", "PLR2004", "INP001"]`: asserts are the point, magic numbers are expected values, and the scripts are not a package. In `mkdocs.yml` `exclude_docs`, add `examples/` and `_template/` on their own lines. The trailing slash keeps `examples.md` published.
- [ ] **Step 4: Verify.** `poetry run ruff check docs/examples tests/unit/test_docs_examples.py` → clean. `poetry run python bin/check_one_assert.py` → clean.
- [ ] **Step 5: Commit.** `test(docs): run every docs example and match it to its page`.

### Task 2: Module page contract, subpackages and wave-1 stubs

**Files:**
- Create: `src/puremaths/{special,prob,numerical,linalg,stats}/__init__.py`, each holding a one-line module docstring and nothing else.
- Create: `docs/_template/module.md`
- Create: `docs/{special,prob,numerical,linalg,stats}/index.md`
- Create: the six wave-1 stubs (Global Constraints).
- Create: `tests/unit/test_docs_module_pages.py`
- Modify: `docs/AGENTS.md` (new section `## Module pages`)
- Modify: `AGENTS.md` (new section `## Subpackages`)
- Modify: `mkdocs.yml` (`nav:`)

**Interfaces:**
- Produces: a **module page** is any `docs/<sub>/<name>.md` where `<sub>` is a non-underscore package directory under `src/puremaths/` and `<name>` is not `index`. The set is derived from `src/`, never listed (boundary rule 3).

- [ ] **Step 1: Write the failing test.** `test_docs_module_pages_have_sections_in_order(path_page)`, parametrized over the module pages as defined above. Read each page's `## ` headings in order, filtered to the five section names. Assert that list equals the Global Constraints list.
- [ ] **Step 2: Run it.** Expected: zero cases, because no subpackage exists yet. Then create the five `__init__.py` files and one stub without its `## Use cases` heading; expected: FAIL naming that page.
- [ ] **Step 3: Write the template and rule.**
  - `docs/_template/module.md` has the five headings. Under each heading, one italic line says what belongs there:
    - Theory: concepts and formulas in `$…$`/`$$…$$`; cite the source and flag known errata.
    - From formula to code: the algorithm chosen, its time/space complexity, and stability and edge cases.
    - Usage: the fenced `--8<--` include of the example.
    - Use cases: real situations, ending in a `### When to use which` table when the module offers alternatives.
    - API reference: `::: puremaths.<sub>.<module>`.
  - `docs/AGENTS.md` `## Module pages` (≤ 15 lines): path rule, copy the template, the example convention from Task 1, add the `:::` directive only in the PR that creates the module, and register the page in `nav:` under **Modules** in the same commit.
  - Root `AGENTS.md` `## Subpackages`: one line per subpackage, then the dependency direction `special`, `numerical` → `prob` → `stats`; `linalg` depends only on the container.
- [ ] **Step 4: Write the pages.**
  - Each `docs/<sub>/index.md`: a two-sentence overview and a table of its module pages.
  - Each wave-1 stub: the five headings, each with `_Written with #<issue>._`, and no `:::` directive or import path (Global Constraints).
  - `nav:` gains one top-level `Modules:` entry, placed after `Guide`, with one section per subpackage: Special functions, Numerical methods, Probability, Linear algebra, Statistics. Each section lists its `index.md` followed by its wave-1 pages.
- [ ] **Step 5: Verify.**
  - `poetry run pytest tests/unit/test_docs_module_pages.py -v`: 6 PASS.
  - `python bin/check_docs_gap.py --root .`, `poetry run python bin/check_docs_sections.py`, `poetry run python bin/check_docs_code_refs.py`, `bash bin/check_docs_boundary.sh --root .`: all clean.
  - `poetry run mkdocs build --strict`: clean.
- [ ] **Step 6: Commit.** `docs: add the module page contract, subpackages and wave-1 stubs`.

### Task 3: Maths rendering

**Files:**
- Create: `docs/javascripts/mathjax.js`
- Modify: `mkdocs.yml` (`markdown_extensions`, `extra_javascript`)
- Modify: `docs/prob/distribution.md` (one formula under Theory, as the render probe)

- [ ] **Step 1: Configure.**
  - `markdown_extensions`: add `- pymdownx.arithmatex: {generic: true}`.
  - `extra_javascript`: list `javascripts/mathjax.js`, then the pinned MathJax URL.
  - `mathjax.js` is the MkDocs Material MathJax recipe:
    - set `window.MathJax`, with `tex.inlineMath` `[["\\(", "\\)"]]`, `displayMath` `[["\\[", "\\]"]]`, `processEscapes` and `processEnvironments` true, and `options.ignoreHtmlClass` `".*|"` / `processHtmlClass` `"arithmatex"`;
    - subscribe to `document$`, which calls `MathJax.startup.output.clearCache()`, `typesetClear()`, `texReset()` and `typesetPromise()`, so instant navigation re-typesets.
- [ ] **Step 2: Add the probe.** Under `## Theory` in `docs/prob/distribution.md`: `$$F(x) = P(X \le x)$$`.
- [ ] **Step 3: Verify.** `poetry run mkdocs build --strict`, then `grep -c 'class="arithmatex"' site/prob/distribution/index.html` → ≥ 1. Serve it (`poetry run poe docs_serve`), open the page, and confirm the formula is typeset in both light and dark schemes.
- [ ] **Step 4: Commit.** `docs: render LaTeX with arithmatex and pinned MathJax 3.2.2`.

### Task 4: Generated API reference

**Files:**
- Modify: `pyproject.toml` and `poetry.lock` via `poetry add --group docs "mkdocstrings[python]"`
- Modify: `mkdocs.yml` (`plugins:` and `nav:`)
- Modify: `docs/api/reference.md` (kept, see the ruling below)
- Modify: `docs/api/index.md`

> **Ruling during execution:** `docs/api/reference.md` was kept rather than deleted.
> `bin/check_docs_drift.py` requires every `__all__` name to appear in it, so it stays as the
> public-name index and ends in `::: puremaths`. Step 2's delete and the `::: puremaths` in
> `docs/api/index.md` did not ship; spec ASM-005 records the same change.

- [ ] **Step 1: Configure.**
  - `mkdocs.yml` gets its first `plugins:` block. It must list `- search` first, because declaring `plugins:` drops the implicit search.
  - Then `- mkdocstrings` with `handlers.python.paths: [src]` and `options`: `docstring_style: numpy`, `show_source: true`, `show_root_heading: true`, `members_order: source`.
- [ ] **Step 2: Generate the reference (as shipped, per the ruling above).**
  - Keep `docs/api/reference.md` and its nav line as the public-name index, ending in
    `::: puremaths` as the package-level reference, which is also the plugin smoke test.
  - Rewrite `docs/api/index.md`:
    - one paragraph saying each module's reference lives at the end of its page under **Modules**;
    - the table lists the reference page and the subpackage index pages;
    - keep the "Growing this section" rationale.
- [ ] **Step 3: Verify.**
  - `poetry run mkdocs build --strict`: clean.
  - `grep -c 'doc-heading' site/api/reference/index.html` → ≥ 1.
  - `poetry run python bin/check_docs_sections.py` and `python bin/check_docs_gap.py --root .`: clean.
  - `bash bin/lint_deps.sh`: clean, since deptry scans `src/` only.
- [ ] **Step 4: Commit.** `docs: generate the API reference with mkdocstrings`.

### Task 5: Full gate and PR

- [ ] **Step 1:** Rebase onto `origin/main` once #40 has merged, then run `poetry run poe lint`, `poetry run poe unit_tests` and `poetry run pre-commit run --all-files`. Expected: all green.
- [ ] **Step 2:** Push and open the PR (`s:gh-create-pr`), body in `.specs/features/module-docs/pr.md`. It says that wave 1 (#41, #10, #12, #13, #17, #20) is unblocked once the PR merges, and that no wave-1 PR may touch `mkdocs.yml` (each adds the `:::` directive inside its own page).
- [ ] **Step 3:** Merge when CI and the review gates are green (standing rule), then dispatch wave 1.
