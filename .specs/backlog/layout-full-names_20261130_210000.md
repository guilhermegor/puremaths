# Work ledger — layout with whole-word names and leaf folders

Branch `refactor/layout-full-names`. Owner decisions of 2026-11-30, applied before wave 1
(#41, #10, #12, #13, #17, #20) so no subagent builds in the old place.

## Done

- [x] `prob` → `probability`, `stats` → `statistics`, `linalg` → `linear_algebra` (src and docs).
- [x] `probability/interface/` and `statistics/descriptive/` created for wave 1; the other
      leaf folders (`discrete/`, `continuous/`, `multivariate/`, `random_generation/`,
      `tail_bounds/`, `inference/`, `estimation/`) are created by the first PR that fills them.
- [x] Stub pages mirror the modules wave 1 will create: three for #41, five for #20.
- [x] Docs checks walk folders at any depth; the `:::` directive is the dotted module path.
- [x] `tests/unit/test_package_layout.py`: a public package holds subpackages or modules,
      never both, with a should-fail case.
- [x] `AGENTS.md` and `docs/AGENTS.md`: names, layer graph, no flat re-exports, page path
      mirrors module path, test folders never take a stdlib name.
- [x] The 26 open issues were rewritten to the new names (outside the repo, via the API).

## Open

- [x] Hardening items from `module-docs_20261130_195500.md` still apply (import-linter
      layers contract, a page without a module, a page missing from nav). Done in #52.

## Decisions

- #20's modules: `central_tendency`, `dispersion`, `quantiles`, `moments`, `covariance`.
- #16 → `probability/random_generation/`, #46 → `probability/tail_bounds/` (owner picked the names).
- A leaf folder's `__init__.py` may re-export its own modules; parent packages stay empty.
