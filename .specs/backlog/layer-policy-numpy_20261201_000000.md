# Work ledger — allow numpy in the public layer (#58)

Branch `chore/58-layer-policy-numpy`. Every wave-1 PR failed the Layer Import Policy step
because `__root__` allowed no third-party import.

## Done

- [x] `numpy` added to `layers.__root__.allow` in `.layer-policy.yaml`, with the reason.
- [x] Verified: `bin/check_layer_imports.py` passes with #17's `linear_algebra/core.py` in place.

## Open

- [ ] Wave-1 branches (#53–#57, #20) rebase onto main once this merges.

## Decisions

- The allowance is the container half of numpy only; ruff TID251 keeps banning the
  algorithmic half, so no second list is needed here.
