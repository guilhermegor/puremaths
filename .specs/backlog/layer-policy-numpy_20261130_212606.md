# Work ledger — allow numpy in the public layer (#58)

Branch `chore/58-layer-policy-numpy`. Every wave-1 PR failed the Layer Import Policy step
because `__root__` allowed no third-party import.

## Done

- [x] `numpy` added to `layers.__root__.allow` in `.layer-policy.yaml`, with the reason.
- [x] Verified: `bin/check_layer_imports.py` passes with #17's `linear_algebra/core.py` in place,
      and with #20's nested `statistics/descriptive/*.py` (20 modules, all resolve to `__root__`).

## Open

None. Rebasing the wave-1 branches onto main is tracked on their own PRs.

Completed — kept as a record.

## Decisions

- The allowance is the container half of numpy only; ruff TID251 keeps banning the
  algorithmic half, so no second list is needed here.
