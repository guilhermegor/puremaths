# AGENTS.md

Guidance for agents working in this repository.

## Engineering principles

Read `PRINCIPLES.md` for the single-responsibility and function-design rules this project follows.

## Shared conventions

The boundary rules, data-handling guardrails, runtime type-checking notes, naming and
file-naming conventions, tooling summary and the project-memory rule are shared by every
BlueprintX skeleton and live in `.claude/CLAUDE.md` (single source:
`templates/common/CLAUDE.md`). Read that file before editing code: only Claude Code
loads it on its own, other agents must be told to. This file keeps only what is
specific to this skeleton.

⚠️ The shared boundary rule 1 (the seam knows the vendor) has one tier-specific twist here:
a caller imports the seam **package-qualified** —
`from <project_name>._internal.utils.http_downloader import download_file` — never a bare
`from utils…`, which resolves only by accident of `sys.path` and breaks once the wheel is
installed.

## What this template is

A **PyPI-ready Python library starter**. A clean, importable package with CI, pre-commit,
tests, docs, and PyPI + Test-PyPI release workflows ready to go. It is scaffolded by
BlueprintX into a new project directory; the scaffold replaces the `<project_name>` package
directory and the `pyproject.toml` placeholders via `envsubst`.

## Layout

```
src/<project_name>/
    __init__.py            # the public API surface (control it with __all__)
    <subpackage>/          # one per roadmap area, whole-word names (see Subpackages)
    _internal/             # PRIVATE — ships in the wheel, but not a public API
        utils/             # vendored helpers (dtypes, tabular_reader, retry/, http_downloader,
                           #   text, zip_extractor, br_identifiers, typing/)
        config/            # ALL private structural declarations (one config/CLAUDE.md maps them)
            contracts/     # FileContract declarations (one per input source)
            ports/         # private behavioural ABCs (hexagonal ports; ABCTypeCheckerMeta) — opt-in
            # schemas/     # (opt-in) Pydantic models mirroring an external standard, or the
                           #   library's own product — the ONLY home of pydantic models
                           #   (check-layer-imports allows pydantic only in config and utils);
                           #   never re-exported: check-all-exports bans `_internal` names in __all__
tests/
    unit/  integration/  performance/
```

**Public vs private.** Consumers import `<project_name>` (your core). Everything under
`<project_name>._internal` is vendored support code: it ships inside the wheel (so imports
resolve after `pip install`), but the leading underscore marks it off-limits — keep it out
of your public `__all__`. The internal imports are package-qualified
(`from <project_name>._internal.utils.dtypes import …`).

**Consumer-built schema models stay in `_internal/config/schemas/`.** When the models are the
library's product (consumers construct them), the file location is still an implementation
detail: re-export each class from the package `__all__` and let consumers write
`from <project_name> import X`, never the `_internal` path. Do not move them to a public
`schemas/` package. Accepted cost: the class's `__module__` (tracebacks, mkdocstrings paths,
pickles) shows the `_internal` path, so moving the file later is a pickle-compatibility change.

## Subpackages

- `special/` — gamma, beta, their incomplete forms, erf.
- `numerical/` — interpolation, root finding, quadrature, differentiation, optimization.
- `probability/` — distributions behind one SciPy-style interface (`pdf`, `cdf`, `ppf`, `sf`,
  …), in folders: `interface/` (the base classes), `discrete/`, `continuous/`,
  `multivariate/`, `random_generation/`, `tail_bounds/`.
- `linear_algebra/` — matrix operations by hand; NumPy arrays are only containers.
- `statistics/` — in folders: `descriptive/`, `inference/` (hypothesis tests), `estimation/`
  (method of moments, maximum likelihood).
- `metrics/` — scores of a fit and model selection.

Names are whole words, never abbreviations. A folder is created by the first PR that puts a
module in it, so the list above is the target layout, not what exists today.

Dependencies run one way: `linear_algebra` → `special`, `numerical` → `probability` →
`statistics.descriptive` → `metrics` → `regression` → `statistics.estimation` →
`statistics.inference`. A subpackage may import any subpackage below it, directly or not (`statistics`
may import `special` or `linear_algebra`), never one beside or above it: `special` and
`numerical` do not import each other. `linear_algebra` is the bottom layer and imports no other
subpackage, only the NumPy container and `_internal`, so multivariate Newton in `numerical` and
covariance matrices in `statistics` can use its solvers. `regression` (#30)
is on the roadmap but not created yet. The [architecture page](docs/architecture.md) holds the
layers, patterns, errors and numerical contract (#75).
`tests/unit/test_layers.py` enforces the finer order of that page.

**A package holds subpackages or modules, never both** (besides `__init__.py`);
`tests/unit/test_package_layout.py` enforces it. **No flat re-exports:** a parent package's
`__init__.py` holds only its docstring, and users import from the leaf folder —
`from puremaths.probability.discrete import Binomial`. A leaf folder's `__init__.py` may
re-export its own modules' public names.

Each module's study page mirrors its path: `src/puremaths/a/b/m.py` is documented by
`docs/a/b/m.md` (see `docs/AGENTS.md`). Test folders mirror the package too, but never take a
stdlib module's name: `tests/unit/test_statistics/`, not `tests/unit/statistics/`, which
shadows Python's `statistics` once pytest puts `tests/unit` on `sys.path`.

## Architecture

- **One public class per module/file.** The public class is named after the file
  (`user_service.py` → `UserService`). When helpers share no state and need no lifecycle,
  prefer **module-level functions** over a utility class. A private/shared base class gets
  its **own** `_`-prefixed file (`_base_reader.py`) — never share a module with a public
  class.
- **Result types are exempt from that rule.** A frozen dataclass that only carries a result,
  with no behaviour of its own, lives in the module of the functions that return it (#64). When several modules of a folder
  return it, it lives in a private module of that folder, re-exported by its `__init__.py`.
- **Separate I/O from logic**: pure functions in the core, side effects at the edges.
- Reach for a class only when there is **state + lifecycle**, **interface conformance**, or
  **dependency injection** — otherwise a module of functions is the right shape.
- **No redundant package-name subfolder.** When the package's whole purpose is one domain
  (e.g. `calendars`), do **not** nest a subfolder that repeats the package name
  (`src/<project_name>/<project_name>-ish/`) — the package name already conveys the scope. Keep
  public modules **flat** at `src/<project_name>/` (`src/<project_name>/calendar_br.py`), and put
  non-exported abstract bases / internals under `_internal/`.
- **On migration, reuse the target's own implementation.** When lifting code in from another
  repo, if this project already has an equivalent module (its own `_internal` typing engine, a
  helper), rewrite the imports to **this** project's version and discard the source's duplicate —
  never vendor a second copy (DRY). The scaffold's own `rewrite_internal_imports` embodies this.

## Conventions (inherited from `templates/python-common/`)

- **Ruff**: linter + formatter. Line-length 99, 4-space indent, double quotes, NumPy docstrings.
- **Pre-commit**: ruff, pydocstyle, codespell, commitizen, gitlint, unit + integration
  tests, coverage badge.
- **Tests**: `pytest` — `poe unit_tests`. Write
  pytest-style functions with fixtures, not `unittest.TestCase`.
- **Explicit column typing & Brazilian identifiers** — if the library touches pandas, type
  every DataFrame on load via `apply_dtypes` (`_internal.utils.dtypes`, never pandas'
  inference), route reads through `_internal.utils.tabular_reader`, and use
  `_internal.utils.br_identifiers` for CNPJ/CPF (alphanumeric-aware for the 2026 CNPJ).
- **No `.env`** — a distributable library has no runtime env to seed (unlike the service
  tiers), so none is shipped. This does not block the opt-in OTLP log exporter
  (`_internal/utils/otel_logging.py`, blueprintx#438): it reads
  `OTEL_EXPORTER_OTLP_ENDPOINT` etc. from the **consumer's own process environment** at call
  time — the same "the host configures the env, the library ships no file" pattern
  `ts_lib.sh` already uses. `configure_otel_logging(logger)` is injected, never auto-run on
  import, matching the dependency-injection rule below.
- **Logging via dependency injection** — never hard-import a logging backend in a helper;
  inject a logger (stdlib default), as `_internal/utils/retry/log_emitter.py`'s `LogEmitter`
  shows. The
  in-repo `logs.py` helper is **opt-in** at scaffold time; see `_internal/utils/CLAUDE.md`.
- **Every imported package is a direct dependency.** If a module `import`s a package, declare
  it in `pyproject.toml` — even when it is already installed transitively via another dep. A
  transitive presence is an accident of another package's tree and breaks silently the day that
  package drops or version-caps it. Run `poetry add <pkg>` for anything you import.

  **This is now enforced, not advised**: `bin/lint_deps.sh` runs `deptry` over `src/` in
  `poe lint`, the `lint-deps` pre-commit hook and CI. Its first run found the rule already
  broken in the tiers that ship it, which is the argument for the gate — the DDD tiers imported
  pandas in five `utils/` modules while declaring it nowhere, reaching them only through a
  business-day calendar that happens to depend on it. Two things worth knowing before working
  around it:

  - **A guarded import is still an import.** `try: import numpy / except ModuleNotFoundError:`
    degrades gracefully at runtime and changes nothing about the declaration — that pattern is
    why `numpy` went undeclared for as long as it did.
  - **Configuration lives in `pyproject.toml`'s `[tool.deptry]` block, never in a shared
    `deptry.toml`.** deptry takes its dependency list from the same file it takes its settings
    from, so `--config <other>` silently re-points it at a manifest that declares nothing.

## Releasing to PyPI

Two workflows ship under `.github/workflows/` (present only when a GitHub remote is set up):

- `release-test-pypi.yaml` — publish to **Test PyPI** first (`workflow_dispatch`).
- `release-pypi.yaml` — publish to **PyPI**, cut a GitHub release, then deploy the **versioned
  docs** with `mike deploy --update-aliases <X.Y> latest` (skipped for prereleases, so a suffixed
  version never moves `latest`).

Both validate the `version` input before anything else runs: `X.Y.Z`, optionally followed by a
PEP 440 pre/post/dev suffix (`1.2.3`, `1.2.3rc1`, `1.2.3-rc.1`, `1.2.3.post1`). A rejected value
means retyping it, not deleting a pushed tag.

**Docs are versioned via [mike](https://github.com/jimporter/mike)** and served from the
`gh-pages` branch — `docs.yml` is a strict *build check only* and never deploys. Pages must be
set to "Deploy from a branch → gh-pages" via `poe enable_pages`, which waits until the first
release creates that branch. See `docs/contributing.md`.

Both gate on the version being greater than what is already published, build with Poetry,
and publish through **OIDC trusted publishing** (`pypa/gh-action-pypi-publish`) — no token
secrets are needed. Register a **pending publisher** once per index (pypi.org and test.pypi.org):

- PyPI: workflow `release-pypi.yaml`, environment `release-pypi`.
- Test PyPI: workflow `release-test-pypi.yaml`, environment `release-test-pypi`.

The first `release-pypi.yaml` run creates the `gh-pages` branch, but `GITHUB_TOKEN` cannot set
the Pages source (it needs admin rights). The `deploy_docs` job prints the remedy in its job
summary: run `poe enable_pages` once afterwards.

## Extending this template

- Keep `src/<project_name>/` as the importable package root; grow the public API there.
- Add sub-packages as the project grows — do not dump everything into `main.py`.
- Mirror the test folder hierarchy to match the package structure.
- Drop `_internal/config/contracts` (and the pandas deps) if the library never reads
  tabular inputs.

## Placeholder files (remove before 1.0.0)

The starter `main()` (its module, test, re-export and docs) was removed in puremaths#3. The
remaining unused scaffold modules are removed before 1.0.0 in puremaths#23.

## Dependency boundary (puremaths-specific)

Every algorithm is written by hand; the old stpstone code and external libraries are a
specification and a test oracle, never an implementation.

- **Runtime:** `numpy` only, as a container — `ndarray`, dtypes, indexing, broadcasting,
  elementwise arithmetic, `asarray`/`zeros`/`ones`/`sum`/`cumsum`.
- **Banned in `src/`** by ruff `TID251` (`ruff.toml`, `[lint.flake8-tidy-imports.banned-api]`):
  `scipy`, `sklearn`, `statsmodels`, `sympy`, `cvxopt`, `mystic`, `numdifftools`, and the
  algorithmic half of numpy (`linalg`, `random`, `polynomial`, `fft`, `std`, `var`, `cov`,
  `corrcoef`, `percentile`, `quantile`, `median`, `polyfit`, `interp`, `gradient`, `trapz`,
  `trapezoid`). `banned-api` also catches attribute access such as `np.linalg.solve`.
- **Allowed in `tests/`** as oracles: the same libraries. `scipy` is in the dev group
  (Python below 3.15); for any other, the PR whose test first needs it adds it with
  `poetry add --group dev <package>`.
- **Inputs:** route every vector argument through
  `puremaths._internal.utils.arrays.as_float_array`, which accepts list, tuple, nested lists,
  `range` and `ndarray`, and rejects `dict`, `set` and complex values with `TypeError`.
  Numeric strings (`["1.5"]`) are converted. Do not add a local complex check in a module.
- Signatures use `float`, never `Decimal`: these values approximate irrationals, and the
  dominant error is the method's truncation error, not decimal representation.

## Citing sources (puremaths-specific)

Every function, method or class whose algorithm comes from a book, paper, blog or course
cites it in a numpydoc `References` section, so a formula can be audited against its source
(puremaths#62).

- **Structure:** numbered notes `.. [1]` in `References`, placed after `Notes` and before
  `Examples`; cite them inline as `[1]_` next to the formula they back.
- **Content:** ABNT shape with English connectives (`2nd ed.`, `Chap.`, `Sec.`, `p.`); keep
  the title in its original language; give the ISBN for a book (it pins the edition, and
  chapter numbering changes between editions).
- **Honesty:** cite only what was actually checked against the source. If only the chapter
  was checked, cite the chapter; a page number appears only when that page was opened. Never
  invent a location.
- A library used only as a test oracle (scipy, statsmodels) is not a source: the test shows it.
- `bin/check_comment_language.py` skips a docstring's `References` section (up to the next
  section header), so a Portuguese title or imprint needs no `lang:pt-ok` marker, which would
  show in the rendered docs. Only docstrings get this exemption: a `# References` comment block
  is still checked, and a test pins it. Accepted cost: any
  prose under that header goes unchecked, so keep commentary in `Notes`.
- mkdocstrings (Griffe) renders `References` as an admonition with the `.. [1]` and `[1]_`
  markers as plain text, not links.
- A docstring with LaTeX backslashes is raw (`r"""`, ruff D301), so write single backslashes.

An excerpt: a real function also needs its `Parameters` and `Returns` sections.

```python
def binomial_pmf(int_k: int, *, int_n: int, float_p: float) -> float:
    r"""Return :math:`P(X = k)` for :math:`X \sim B(n, p)`, as derived in [1]_.

    Notes
    -----
    .. math::

        P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}

    References
    ----------
    .. [1] COSTA NETO, P. L. O.; CYMBALISTA, M. *Probabilidades: resumos
       teóricos, exercícios resolvidos, exercícios propostos*. 2nd ed. rev.
       São Paulo: Blucher, 2006. ISBN 978-85-212-0383-4. Chap. 4, Sec. 4.1.3,
       p. 87, eq. (4.6).
    """
```
