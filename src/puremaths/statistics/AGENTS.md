# AGENTS.md — `puremaths.statistics`

Rules for this section only. Layers, errors, the numerical contract and sharing are in the
[architecture page](../../../docs/architecture.md); parameter names are in
[Naming parameters](../../../docs/contributing.md#naming-parameters). Items marked **proposed**
await the owner (#75).

- Folders: `descriptive/`, `inference/` (hypothesis tests), `estimation/`. Tests are grouped by
  the question they answer, not by parametric or rank-based.
- Tests of one question share parameters and result type; the p-value is always in the same place.
- **Proposed:** every test returns `HypothesisTestResult`, and never stores a significance level.
- **Proposed:** `inference` and `estimation` may import `regression` and `metrics`;
  `descriptive` may not. `inference` may import `estimation`, never the reverse.
- Estimation takes an injected `Distribution`; `probability` never imports optimisation.
- State the estimator choice (`int_ddof`, bias correction, quantile type) as a parameter and say
  which library convention the default matches.
- Test folders are `tests/unit/test_statistics/`: `statistics` shadows the standard library.
