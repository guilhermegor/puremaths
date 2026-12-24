# Work ledger — classification metrics (#22)

Branch `feat/22-classification-metrics`, stacked on `feat/21-regression-metrics`.

## Done

- [x] `metrics/classification_metrics.py`: accuracy, confusion matrix, precision, recall, F1
      (binary, macro, micro), ROC AUC by rank statistic and adjusted Rand, with tests against
      scikit-learn, study page and example.

## Decisions

- Labels are whole numbers below 2**53; fractions raise.
- A zero denominator raises instead of returning 0.0 as scikit-learn does.
- ROC AUC takes `int_positive_label` (1 by default), not the larger label.
- Adjusted Rand returns 1 for identical trivial partitions, where the formula is 0/0.
