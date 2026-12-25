# Work ledger: discrete distributions II (#42)

Branch `feat/42-discrete-distributions-ii`.

## Done

- [x] `DiscreteUniform`, `Pascal`, `Hypergeometric`, tests, pages, examples.

## Open

- [ ] Pascal beyond a mean of `10**7` needs an incomplete beta for larger shapes.
- [ ] `skewness`, `kurtosis` and `entropy` of Pascal.
- [x] Hypergeometric `skewness` and `kurtosis` in closed form; `moment` and `entropy` from masses
  built by neighbour ratios.

## Decisions

- Uniform and hypergeometric are `FiniteDiscreteDistribution` with closed forms; Pascal is
  `DiscreteDistribution`, having infinitely many points.
- The hypergeometric mass is three binomial masses (Loader), reusing the binomial's `_log_mass`.
- Its tails are direct sums on the far side of the mean: there is no incomplete function to call.
