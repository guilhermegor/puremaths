# Tiny and huge values in elimination (#78)

Branch `fix/78-negligible-underflow`.

## Done

- [x] Raw Gaussian kernels, subnormal fill-in, the lost-product `solve` case and the retry cases
      return the right value.

## Decisions

- No negligibility test. A float64 run that raises no overflow, underflow or invalid flag rounded
  exactly as it would with an unlimited exponent range (IEEE 754 flags underflow only when the
  range changes the rounded value), so it is kept. Any flag repeats the elimination on
  (fraction, exponent) pairs: each multiply, divide and subtract rounds once to 53 bits and
  nothing is dropped. `solve` eliminates `[A | b]` together. A test compares the wide elimination
  bit for bit with `Fraction` arithmetic rounded to 53 bits.
- What is left is ordinary rounding of partial pivoting, which the flags do not report.
- Pivot growth beyond 2**1023 still raises: such factors carry no correct digit.
- `matrix_rank` refuses, in the wide run only and only for a count below `min(shape)`, an entry
  above the tolerance that an update rounds away whole: three seeded cases used to raise and would have returned 2 for rank 3.

## Open

- [ ] On the `negligible` pool `determinant` (1 case) and `matrix_rank` at zero tolerance (4) are
      wrong by rounding alone, as before this branch. One determinant is `-inf` for -3.5e307.
- [ ] Equilibration or a tolerance argument for `solve`: owner decision.
