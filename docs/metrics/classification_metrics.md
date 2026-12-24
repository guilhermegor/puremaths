# Classification metrics

How often predicted classes are right, how well a score ranks the positives, and how much two clusterings agree.

## Theory

For one class taken as positive, $TP$, $FP$ and $FN$ count the true positives, false positives and false negatives:

$$\text{precision}=\frac{TP}{TP+FP},\qquad \text{recall}=\frac{TP}{TP+FN},\qquad F_1=\frac{2TP}{2TP+FP+FN}.$$

Accuracy is the share of observations predicted correctly. The confusion matrix holds in $[i,j]$ the observations of true class $i$ predicted as $j$.

The area under the ROC curve equals the Mann-Whitney statistic over the number of (positive, negative) pairs, where a tie is half a win:

$$\text{AUC}=\frac{U}{n_+\,n_-}.$$

The adjusted Rand index counts the pairs of observations that two clusterings put together, and subtracts what chance would give:

$$ARI=\frac{\sum_{ij}\binom{n_{ij}}{2}-E}{\tfrac12\left[\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\right]-E},\qquad E=\frac{\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}}{\binom n2}.$$

## From formula to code

- **Labels** are whole numbers: integers, booleans or whole floats, below $2^{53}$ in magnitude. Numeric strings are converted; encode other strings first. A fraction raises, so probabilities passed as labels are caught.
- **Averaging.** `"binary"` scores the class `int_positive_label` (1 by default) and needs at most two classes. `"macro"` is the plain mean over every class of both inputs. `"micro"` pools the counts, so its precision, recall and F1 all equal the accuracy.
- **Zero denominator.** Precision of a class never predicted, and recall of a class never observed, raise `ValueError`; scikit-learn returns 0.0 with a warning. Under `"macro"`, one such class is enough. F1 is defined, and 0, for a class that is only observed or only predicted.
- **A class that appears only in the predictions** has precision 0, F1 0 and no recall.
- **ROC AUC** sorts the scores once and counts, group by group of tied scores, the pairs won. The count is an exact integer. It needs exactly two classes, one of them the positive one. scikit-learn takes the larger label as positive; here it is `int_positive_label`.
- **Adjusted Rand** uses exact integer pair counts. The formula is $0/0$ only for identical trivial clusterings (one group each, or all singletons), and returns 1 there.
- **Domain.** Non-empty, one-dimensional inputs of equal length; NaN and infinity raise `ValueError`, scores included.
- **Accuracy.** For generated data, results agree with scikit-learn to $10^{-12}$.
- **Cost.** ROC AUC and the sorted class lists are O(n log n); the confusion matrix needs O(k²) memory for $k$ classes; the rest is O(n).

## Usage

```python
--8<-- "docs/examples/metrics/classification_metrics.py"
```

## Use cases

Evaluating a fraud or default classifier, comparing models on unbalanced classes, checking a clustering against known groups.

### When to use which

| Situation | Use | Why |
|---|---|---|
| Balanced classes, equal costs | `accuracy_score` | One plain share |
| A false alarm is costly | `precision_score` | Penalises false positives |
| A miss is costly | `recall_score` | Penalises false negatives |
| One number balancing both | `f1_score` | Harmonic mean |
| Rare classes must count | `str_average="macro"` | Every class weighs the same |
| A score, no threshold yet | `roc_auc_score` | Judges the ranking alone |
| Clusters with arbitrary names | `adjusted_rand_score` | Ignores label names |

## API reference

::: puremaths.metrics.classification_metrics
