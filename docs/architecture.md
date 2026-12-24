# Architecture

How `puremaths` is put together: the layers, the pattern of each part, errors, numerical limits and
how to add a module. Parameter names have their own page:
[Naming parameters](contributing.md#naming-parameters).

Two marks appear below. **Proposed** is not yet accepted by the owner. **Not yet in the code** is a
rule that current or in-review code does not follow. Anything unmarked is decided.

## Layers

A part may import any part above it in this table, directly or not, and never one in its own row or
below it. `_internal` is support code that every row may import.

| Row | Part | Holds |
|-----|------|-------|
| 1 | `linear_algebra` | matrix and vector operations |
| 2 | `special`, `numerical` | special functions; interpolation, roots, quadrature, differences, fits |
| 3 | `probability` | distributions, random generation, tail bounds |
| 4 | `statistics.descriptive` | means, dispersion, quantiles, moments, covariance |
| 5 | `metrics` | scores of a fit, model selection |
| 6 | `regression` | models with `fit` and `predict` |
| 7 | `statistics.estimation` | parameter estimation |
| 8 | `statistics.inference` | hypothesis tests |

**Proposed:** rows 4 to 8. Today's graph is `linear_algebra` → `special`, `numerical` →
`probability` → `statistics`, with `metrics` and `regression` still to be placed. With `statistics`
as one layer below `regression`, the regression diagnostics
([#38](https://github.com/guilhermegor/puremaths/issues/38)) and the stationarity tests
([#39](https://github.com/guilhermegor/puremaths/issues/39)) could not import the least-squares fit
they are built on. Splitting `statistics` across two rows fixes that without moving a module.

**Not yet in the code:** no check enforces the layers
([#52](https://github.com/guilhermegor/puremaths/issues/52)).

## The parts

| Part | Pattern | Why |
|------|---------|-----|
| `linear_algebra` | module functions | no state; one algorithm per operation |
| `special` | module functions, with a dispatch table per numerical region | a new region is a new entry, not a new `if` |
| `numerical` | one function per method, interchangeable (Strategy by function) | a caller swaps `brent` for `bisection` by passing another function |
| `probability` | base classes with Template Method; consumers take an injected `Distribution` | a law has parameters (state) and shares defaults |
| `statistics.descriptive` | module functions | no state |
| `statistics.inference` | functions returning one result type | tests of one question replace each other |
| `statistics.estimation` | functions taking a `Distribution` | `probability` never depends on optimisation |
| `metrics` | functions; model selection takes a `fit`/`predict` Protocol | a model with `fit(array_x, *, array_y)` and `predict(array_x)` plugs in without inheritance |
| `regression` | classes with `fit` and `predict` | a fitted model holds coefficients |

**Special functions are not distributions.** Gamma and beta in `special` are the functions that
generalise the factorial. The gamma and beta *distributions* are probability laws: they belong in
`probability.continuous` ([#43](https://github.com/guilhermegor/puremaths/issues/43)) and call the
functions in `special`.

## Common shape per family

**Proposed.** Functions that answer the same kind of question share names, parameters and result
type, so one can replace another (that goal is decided; the shapes below are not). A function is the
strategy, so no class is needed. Classes stay where there is state: distributions, fitted models,
generators. The data comes first and everything else is keyword-only. Result types are frozen
dataclasses with no behaviour, defined beside the functions that return them.

### Hypothesis tests

```python
def one_sample_t_test(array_sample: ArrayLike, *, float_mean: float) -> HypothesisTestResult: ...
```

`HypothesisTestResult` holds `float_statistic`, `float_p_value` (`float | None`),
`tuple_degrees_of_freedom` (empty when the test has none, two entries for an F statistic) and
`dict_critical_values` (empty when a p-value exists). The caller compares the p-value with
a significance level, which is never stored in the result.

- **Critical values only.** Where no published formula gives a p-value, `float_p_value` is `None`
  and `dict_critical_values` maps level to value, so a comparison with `None` fails loudly. Do not
  clip a p-value to the edge of a table. KPSS is such a case. Kolmogorov–Smirnov with fitted
  parameters may be another: outside the published approximation (normal law, p below 0.1) only a
  bounded table was found.
- **Which roadmap tests have a p-value**
  ([#37](https://github.com/guilhermegor/puremaths/issues/37) to
  [#39](https://github.com/guilhermegor/puremaths/issues/39); checked against reference
  implementations, not the original papers). KPSS has no formula there, nor does
  Kolmogorov–Smirnov for a fitted exponential law. The KPSS
  [four-point table is interpolated](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/tsa/stattools.py),
  bounded to 0.01–0.10. The others can compute one, with limits:
  - Anderson–Darling: [approximation](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/stats/_adnorm.py) for a normal law with estimated
    parameters; other laws not checked.
  - Kolmogorov–Smirnov: [exact or asymptotic](https://github.com/scipy/scipy/blob/v1.16.0/scipy/stats/_stats_py.py) for a fully specified law. With
    fitted parameters, [Lilliefors](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/stats/_lilliefors.py) covers normal (table or
    approximation) and exponential (table), bounded to 0.001–0.99; other laws not checked.
  - [Shapiro–Wilk](https://github.com/scipy/scipy/blob/v1.16.0/scipy/stats/_morestats.py) (Royston): may be inaccurate above 5000 observations.
  - [D'Agostino K²](https://github.com/scipy/scipy/blob/v1.16.0/scipy/stats/_stats_py.py): the kurtosis part is valid only above 20 observations.
  - Benford: [chi-square](https://github.com/scipy/scipy/blob/v1.16.0/scipy/stats/_stats_py.py), expected counts of at least 5.
  - Augmented Dickey–Fuller: [MacKinnon's approximation](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/tsa/adfvalues.py), asymptotic.
  - Durbin–Watson: [exact or normal approximation](https://github.com/cran/lmtest/blob/1a5c1de8629e650226091ee3c0be33f0b8a42b33/R/dwtest.R), assumes normal errors and
    needs the design matrix.
  - Breusch–Godfrey and Breusch–Pagan: [chi-square or F](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/stats/diagnostic.py).

  The location and association tests
  ([#35](https://github.com/guilhermegor/puremaths/issues/35),
  [#36](https://github.com/guilhermegor/puremaths/issues/36)) were not checked, and neither were
  ANOVA and the joint F test of #38.
- **Not every diagnostic is a test.** VIF and Cook's distance (#38) return their own values.
- **Where the type lives.** Several modules of `inference` return it, so it goes in a private module
  of that folder, re-exported by the folder's `__init__.py`.

### Root finders

```python
def brent(fn_function: Callable[[float], float], *, float_low: float, float_high: float,
          float_tolerance: float = ..., int_max_iterations: int = ...) -> RootResult: ...
```

All scalar finders return `RootResult` (`root`, `iterations`, `converged`). Bracketing ones share
the signature above. Open methods take start values instead of a bracket, and the multivariate one
returns `VectorRootResult`.

### Regression

```python
class LinearRegression:
    def fit(self, array_x: ArrayLike, *, array_y: ArrayLike) -> Self: ...
    def predict(self, array_x: ArrayLike) -> NDArray[np.float64]: ...
```

Nonlinear least squares ([#14](https://github.com/guilhermegor/puremaths/issues/14)) stays a
function in `numerical`: it fits a callable, not a model object.

### Distributions

```python
class Distribution:
    def cdf(self, float_x: float) -> float: ...
    def support(self) -> tuple[float, float]: ...
```

Method names follow SciPy (`pdf`, `pmf`, `cdf`, `ppf`, `sf`, `isf`, `rvs`, `logpdf`).
`support()` returns the two bounds, and `FiniteDiscreteDistribution` holds `points()` and the
summation defaults. **Not yet in the code:** that split is in review
([#55](https://github.com/guilhermegor/puremaths/pull/55)).

## Errors

The package raises one standard set of errors. **Proposed** set: the three package errors subclass
built-ins. An `except` clause on that base keeps working; one on a different built-in does not.

| Situation | Error | Base |
|-----------|-------|------|
| wrong type | `TypeError` | built-in |
| invalid input (shape, sign, NaN, unknown option) | `ValueError` | built-in |
| valid input outside the supported domain | `DomainError` | `ValueError` |
| result not representable, or not accurate enough | `PrecisionError` | `ArithmeticError` |
| a function returning a bare value did not converge | `ConvergenceError` | `RuntimeError` |

- **Proposed:** a quadrature that misses its tolerance raises `PrecisionError`, not
  `ConvergenceError`, so `except ArithmeticError` keeps working.
- **Proposed:** a solver that returns a result object does not raise on non-convergence: it returns
  `converged=False`, as the root finders and least squares already do.
- **Proposed:** users import them from `puremaths.errors`, a folder whose `__init__.py` re-exports the classes
  from `_internal`. The package root cannot hold an `errors.py` module beside its subpackages.
- **Not yet in the code:** none of the three exists. `special` raises `RuntimeError` for shapes it
  cannot resolve and `OverflowError` for overflow; quadrature and differences raise
  `ArithmeticError`.

What the proposal changes for `special` (in review, not on `main` or published, so no user is
affected):

| Raised today | Where | Becomes | Callers catch |
|--------------|-------|---------|---------------|
| `OverflowError` | `gamma`, `beta`: result beyond `float64`; `log_gamma`: its logarithm beyond it | `PrecisionError` | `PrecisionError` or `ArithmeticError`; `except OverflowError` stops catching |
| `RuntimeError` | `log_beta`, `beta`, incomplete gamma and beta: shape too large to resolve | `DomainError` | `DomainError` or `ValueError`; `except RuntimeError` stops catching |
| `RuntimeError` | incomplete gamma and beta: iteration limit reached | `ConvergenceError` | `except RuntimeError` keeps working |
| `ValueError` | pole, non-finite or out-of-range argument | `ValueError` | no change |

Check inputs with guard clauses and early returns, not nested `if`s.

## Numerical contract

**Proposed.** Inside the stated domain, the documented error holds, or a solver that returns a
result object reports `converged=False`. Outside it, the call raises. A silent wrong value is never
acceptable.

- Every module page states its domain and its error, under *From formula to code*.
- Every module has one property test: for generated input, the function raises, reports
  `converged=False`, or agrees with the oracle within the documented error. The test requires a
  minimum number of calls that returned a value, so a function that always raises fails it.
- NaN input raises `ValueError`. Each function states whether it accepts infinity (`cdf(inf)` is
  well defined).

**Not yet in the code:** most pages state no domain; the property test is not everywhere, and
`hypothesis` is not yet a development dependency on `main`; the distribution interface lets NaN
through as NaN.

## Sharing

No algorithm is written twice. **Proposed** homes:

| Used by | Home |
|---------|------|
| one module | private in that module |
| several modules of one section | a private module (`_name.py`) in that section |
| several sections | `puremaths._internal` |

**Proposed:** a real algorithm, such as a triangular solve, is public in the lowest layer that owns it and is
imported from there.

**Not yet in the code:** `numerical` has its own linear solve and back substitution beside those of
`linear_algebra`; root finding and least squares each carry a central-difference Jacobian and an
option check.

## Adding a module

The family shape, the errors and the property test below are **proposed**. Until they are
accepted, raise the built-in errors and follow the closest existing module.

1. Pick the lowest layer that owns the question. A folder holds subpackages or modules, never both.
2. Write `src/puremaths/<part>/<module>.py`: names from
   [Naming parameters](contributing.md#naming-parameters), vector input through
   `as_float_array`, the family shape above, the errors above, `References` for every source.
3. Algorithms are written by hand; NumPy is only the container. Libraries are test oracles.
4. Add the tests, the property test included.
5. Add the study page and the example script, list them in the part's `index.md` and in `nav:`.
6. Read the part's `AGENTS.md` in `src/puremaths/<part>/` if it has one.
