# Work ledger — reject complex array input (#74)

Branch `fix/74-reject-complex-input`.

## Done

- [x] `as_float_array` raises `TypeError` for complex arrays, scalars, lists and object arrays.
- [x] Numeric strings keep converting; documented in the docstring and `AGENTS.md`.

## Open

None here. No module on `main` had a local complex check, so none was removed. The ones added
for the interpolation (#54) and quadrature (#19) work become redundant: remove them there.

## Decisions

- A zero imaginary part is still refused: the dtype decides, not the values.
- A list holding strings is read a second time as an object array: the inferred string
  dtype would turn a `float16`, a bool or a complex number into text.

Completed — kept as a record.
