# Probability

Probability distributions behind one SciPy-style interface (`pdf`, `pmf`, `cdf`, `ppf`, `sf`, `isf`, `rvs`, …). They build on `special` and `numerical`, and `statistics` builds on them. Users import from the folder, never from `puremaths.probability` itself: once #41 ships, `from puremaths.probability.interface import Distribution`.

| Page | Contents |
|---|---|
| [Distribution](interface/distribution.md) | The base class and the generic defaults every distribution inherits |
| [Discrete distribution](interface/discrete_distribution.md) | The base class for distributions with a pmf |
| [Continuous distribution](interface/continuous_distribution.md) | The base class for distributions with a pdf |
| [Random generator](random_generation/generator.md) | Seeded PCG64 uniforms |
| [Normal sampling](random_generation/normal_sampling.md) | Box-Muller and correlated normals |
