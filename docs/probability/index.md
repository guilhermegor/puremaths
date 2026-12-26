# Probability

Probability distributions behind one SciPy-style interface (`pdf`, `pmf`, `cdf`, `ppf`, `sf`, `isf`, `rvs`, …). They build on `special` and `numerical`, and `statistics` builds on them. Users import from the folder, never from `puremaths.probability` itself: once #41 ships, `from puremaths.probability.interface import Distribution`.

| Page | Contents |
|---|---|
| [Distribution](interface/distribution.md) | The base class and the generic defaults every distribution inherits |
| [Discrete distribution](interface/discrete_distribution.md) | The base class for distributions with a pmf |
| [Continuous distribution](interface/continuous_distribution.md) | The base class for distributions with a pdf |
| [Uniform](continuous/uniform.md) | Every point of an interval equally likely |
| [Student t](continuous/student_t.md) | Heavy tails: a mean with unknown variance |
| [Chi-squared](continuous/chi_squared.md) | Sum of squared standard normals |
| [F](continuous/f_distribution.md) | Ratio of two chi-squared variables |
| [Bernoulli](discrete/bernoulli.md) | One trial that succeeds or fails |
| [Binomial](discrete/binomial.md) | Successes in `n` independent trials |
| [Geometric](discrete/geometric.md) | Trials up to the first success |
| [Poisson](discrete/poisson.md) | Events in an interval at a constant rate |
| [Chebyshev bound](tail_bounds/chebyshev.md) | Two-sided tail from the variance alone |
| [Camp-Meidell bound](tail_bounds/camp_meidell.md) | Sharper bound for unimodal symmetric laws |
