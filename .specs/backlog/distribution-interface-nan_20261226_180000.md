# Distribution interface: NaN, finite tails, _isf (#93)

- [x] One NaN check in the base class; the copies in the laws are gone
- [x] Finite laws sum the upper masses for sf; negative moment order refused
- [x] `_isf` hook mirrors `_ppf`
- [ ] Share the quantile search with `probability.continuous` (that module arrives with #97)
- [ ] Drop the `_check_point` copies in the laws of #97 once it is merged
