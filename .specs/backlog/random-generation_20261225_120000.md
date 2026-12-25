# Work ledger: random number generation (#16)

Branch `feat/16-random-generation`.

## Done

- [x] `Generator` (PCG64, explicit state), checked against the published pcg-c output and NumPy.
- [x] `Distribution.rvs` by inverse transform, from uniforms strictly inside `(0, 1)`.
- [x] `box_muller` and `correlated_normals` from a precomputed factor.
- [x] Tests, module pages, examples.

## Open

- [ ] Cholesky factorisation: `linear_algebra` has none yet, so the caller supplies the factor.
- [ ] A faster `rvs` for finite discrete laws: the default costs one exact quantile per draw.
- [ ] hypothesis property test: `hypothesis` is not a development dependency.

## Decisions

- PCG64 over xoshiro256**: NumPy ships it, so it checks bit for bit as a test oracle.
- Seeding follows `pcg64_srandom_r`; seeds are not hashed, so sequences differ from NumPy's.
- A uniform is `(k + 1/2) * 2**-52`, so neither 0 nor 1 can be drawn.
- One private method produces a whole batch: the runtime type check costs more than a draw.
