# AGENTS.md — `puremaths.probability`

Rules for this section only. Layers, errors, the numerical contract and sharing are in the
[architecture page](../../../docs/architecture.md); parameter names are in
[Naming parameters](../../../docs/contributing.md#naming-parameters). Items marked **proposed**
await the owner (#75).

- One class per law, subclassing `DiscreteDistribution`, `FiniteDiscreteDistribution` or
  `ContinuousDistribution`. These base classes, and the `support()`/`points()` split below, arrive
  with PR #55.
- Method names follow SciPy (`pdf`, `pmf`, `cdf`, `ppf`, `sf`, `isf`, `rvs`); SciPy is the test
  oracle.
- `support()` returns the two bounds. A finite discrete law lists its mass points in `points()`.
- Override a default when a closed form is cheaper or more stable (`logpdf`, `sf`, `isf`).
- Consumers annotate against `Distribution`, never a concrete class.
- Parameter names say what they are (`float_shape`, `float_rate`, `float_scale`); the docstring
  maps them to the book's letters and to SciPy's. Test with a rate or scale other than 1.
- Special functions come from `puremaths.special`; never re-derive one here.
