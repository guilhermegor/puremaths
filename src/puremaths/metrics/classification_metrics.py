"""Scores of predicted class labels, of ranking scores, and of two clusterings."""

from collections import Counter
from collections.abc import Callable, Iterable
from itertools import groupby
from math import comb, fsum
from operator import eq, itemgetter
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from puremaths._internal.utils.typing import type_checker
from puremaths.statistics.descriptive._vector import as_sample


FLOAT_EXACT_INTEGER_LIMIT = 2.0**53
INT_BINARY_CLASSES = 2


class _ClassCounts(NamedTuple):
    """Correct predictions, predictions and observations of one class, or of several pooled."""

    int_hits: int
    int_predicted: int
    int_actual: int


@type_checker
def _as_labels(array_input: ArrayLike) -> list[float]:
    """Return class labels as a list, refusing values that do not name a class exactly."""
    arr_labels = as_sample(array_input)
    bool_fraction = (arr_labels % 1 != 0).any()
    if bool_fraction or (np.abs(arr_labels) >= FLOAT_EXACT_INTEGER_LIMIT).any():
        raise ValueError("class labels must be whole numbers below 2**53 in magnitude")
    return arr_labels.tolist()


@type_checker
def _require_same_length(list_first: list[float], *, list_second: list[float]) -> None:
    """Raise when the two inputs do not describe the same observations."""
    if len(list_first) != len(list_second):
        raise ValueError("the two inputs must have the same length")


@type_checker
def _as_label_pair(
    array_first: ArrayLike, *, array_second: ArrayLike
) -> tuple[list[float], list[float]]:
    """Return two label lists of one length."""
    list_first = _as_labels(array_first)
    list_second = _as_labels(array_second)
    _require_same_length(list_first, list_second=list_second)
    return list_first, list_second


@type_checker
def accuracy_score(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> float:
    r"""Return the share of observations whose predicted class is the true one [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels, one-dimensional whole numbers.
    array_y_predicted : ArrayLike
        The predicted labels, same length as ``array_y``.

    Returns
    -------
    float
        The fraction of correct predictions, in ``[0, 1]``.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional, not made of whole numbers, or the lengths
        differ.

    References
    ----------
    .. [1] WIKIPEDIA. *Accuracy and precision*, section on classification.
       https://en.wikipedia.org/wiki/Accuracy_and_precision
    """
    list_y, list_predicted = _as_label_pair(array_y, array_second=array_y_predicted)
    return sum(map(eq, list_y, list_predicted)) / len(list_y)


@type_checker
def confusion_matrix(array_y: ArrayLike, *, array_y_predicted: ArrayLike) -> NDArray[np.int64]:
    r"""Count the observations of each pair of true and predicted class [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels, one-dimensional whole numbers.
    array_y_predicted : ArrayLike
        The predicted labels, same length as ``array_y``.

    Returns
    -------
    NDArray[np.int64]
        A ``(k, k)`` matrix for the ``k`` distinct labels of both inputs, in increasing order.
        Entry ``[i, j]`` counts the observations of true class ``i`` predicted as ``j``.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional, not made of whole numbers, or the lengths
        differ.

    Notes
    -----
    Rows are the true classes and columns the predicted ones; both conventions exist [1]_.
    The memory is O(k^2).

    References
    ----------
    .. [1] WIKIPEDIA. *Confusion matrix*. https://en.wikipedia.org/wiki/Confusion_matrix
    """
    list_y, list_predicted = _as_label_pair(array_y, array_second=array_y_predicted)
    list_labels = sorted({*list_y, *list_predicted})
    dict_index = {float_label: int_index for int_index, float_label in enumerate(list_labels)}
    arr_counts = np.zeros((len(list_labels), len(list_labels)), dtype=np.int64)
    for (float_true, float_guess), int_count in Counter(
        zip(list_y, list_predicted, strict=True)
    ).items():
        arr_counts[dict_index[float_true], dict_index[float_guess]] = int_count
    return arr_counts


@type_checker
def _count_classes(
    list_y: list[float], *, list_predicted: list[float]
) -> dict[float, _ClassCounts]:
    """Return the counts of every class that is observed or predicted."""
    cls_hits = Counter(
        true for true, guess in zip(list_y, list_predicted, strict=True) if true == guess
    )
    cls_predicted = Counter(list_predicted)
    cls_actual = Counter(list_y)
    return {
        label: _ClassCounts(cls_hits[label], cls_predicted[label], cls_actual[label])
        for label in sorted(cls_actual.keys() | cls_predicted.keys())
    }


@type_checker
def _select_positive(
    dict_counts: dict[float, _ClassCounts], *, int_positive_label: int
) -> list[_ClassCounts]:
    """Return the counts of the positive class of a problem with at most two classes."""
    if len(dict_counts) > INT_BINARY_CLASSES or int_positive_label not in dict_counts:
        raise ValueError(
            "binary averaging needs at most two classes, one of them int_positive_label; "
            "for several classes pass str_average='macro' or 'micro'"
        )
    return [dict_counts[int_positive_label]]


@type_checker
def _select_classes(
    dict_counts: dict[float, _ClassCounts], *, int_positive_label: int
) -> list[_ClassCounts]:
    """Return the counts of every class, to be averaged with equal weight."""
    return list(dict_counts.values())


@type_checker
def _pool_classes(
    dict_counts: dict[float, _ClassCounts], *, int_positive_label: int
) -> list[_ClassCounts]:
    """Return the counts of all classes added together."""
    return [_ClassCounts(*map(sum, zip(*dict_counts.values(), strict=True)))]


DICT_AVERAGES = {"binary": _select_positive, "macro": _select_classes, "micro": _pool_classes}


@type_checker
def _divide(tuple_terms: tuple[int, int]) -> float:
    """Return numerator over denominator, refusing the undefined ``0/0``."""
    int_numerator, int_denominator = tuple_terms
    if int_denominator == 0:
        raise ValueError(
            "the score is undefined (zero denominator): a class is never predicted, never "
            "observed, or absent"
        )
    return int_numerator / int_denominator


@type_checker
def _average_score(
    array_y: ArrayLike,
    *,
    array_y_predicted: ArrayLike,
    str_average: str,
    int_positive_label: int,
    fn_terms: Callable[[_ClassCounts], tuple[int, int]],
) -> float:
    """Return the mean of one ratio over the groups of classes that ``str_average`` picks."""
    if str_average not in DICT_AVERAGES:
        raise ValueError(f"str_average must be one of {sorted(DICT_AVERAGES)}")
    list_y, list_predicted = _as_label_pair(array_y, array_second=array_y_predicted)
    list_groups = DICT_AVERAGES[str_average](
        _count_classes(list_y, list_predicted=list_predicted),
        int_positive_label=int_positive_label,
    )
    return fsum(_divide(fn_terms(cls_counts)) for cls_counts in list_groups) / len(list_groups)


@type_checker
def precision_score(
    array_y: ArrayLike,
    *,
    array_y_predicted: ArrayLike,
    str_average: str = "binary",
    int_positive_label: int = 1,
) -> float:
    r"""Return the precision, :math:`TP / (TP + FP)` [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels, one-dimensional whole numbers.
    array_y_predicted : ArrayLike
        The predicted labels, same length as ``array_y``.
    str_average : str, optional
        ``"binary"``: the positive class only, for at most two classes. ``"macro"``: the plain
        mean of the precision of every class. ``"micro"``: one ratio of the pooled counts.
    int_positive_label : int, optional
        The positive class of ``"binary"``; the other averages ignore it.

    Returns
    -------
    float
        The precision, in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, the option is unknown, or a class that enters the average is
        never predicted.

    Notes
    -----
    ``sklearn.metrics.precision_score`` returns 0.0 with a warning where this raises.

    References
    ----------
    .. [1] WIKIPEDIA. *Precision and recall*, section "Definition".
       https://en.wikipedia.org/wiki/Precision_and_recall
    """
    return _average_score(
        array_y,
        array_y_predicted=array_y_predicted,
        str_average=str_average,
        int_positive_label=int_positive_label,
        fn_terms=lambda cls_counts: (cls_counts.int_hits, cls_counts.int_predicted),
    )


@type_checker
def recall_score(
    array_y: ArrayLike,
    *,
    array_y_predicted: ArrayLike,
    str_average: str = "binary",
    int_positive_label: int = 1,
) -> float:
    r"""Return the recall, :math:`TP / (TP + FN)` [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels, one-dimensional whole numbers.
    array_y_predicted : ArrayLike
        The predicted labels, same length as ``array_y``.
    str_average : str, optional
        ``"binary"``, ``"macro"`` or ``"micro"``, as in :func:`precision_score`.
    int_positive_label : int, optional
        The positive class of ``"binary"``; the other averages ignore it.

    Returns
    -------
    float
        The recall, in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, the option is unknown, or a class that enters the average is
        never observed, such as one that appears only in the predictions under ``"macro"``.

    Notes
    -----
    ``sklearn.metrics.recall_score`` returns 0.0 with a warning where this raises.

    References
    ----------
    .. [1] WIKIPEDIA. *Precision and recall*, section "Definition".
       https://en.wikipedia.org/wiki/Precision_and_recall
    """
    return _average_score(
        array_y,
        array_y_predicted=array_y_predicted,
        str_average=str_average,
        int_positive_label=int_positive_label,
        fn_terms=lambda cls_counts: (cls_counts.int_hits, cls_counts.int_actual),
    )


@type_checker
def f1_score(
    array_y: ArrayLike,
    *,
    array_y_predicted: ArrayLike,
    str_average: str = "binary",
    int_positive_label: int = 1,
) -> float:
    r"""Return the F1 score, :math:`2TP / (2TP + FP + FN)` [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels, one-dimensional whole numbers.
    array_y_predicted : ArrayLike
        The predicted labels, same length as ``array_y``.
    str_average : str, optional
        ``"binary"``, ``"macro"`` or ``"micro"``, as in :func:`precision_score`.
    int_positive_label : int, optional
        The positive class of ``"binary"``; the other averages ignore it.

    Returns
    -------
    float
        The score, in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, the option is unknown, or the positive class is absent from
        both inputs.

    Notes
    -----
    It is defined, and zero, for a class that is only observed or only predicted. ``"macro"``
    is the mean of the per-class F1 scores, one of the two formulas in use [1]_ and the one of
    scikit-learn.

    References
    ----------
    .. [1] WIKIPEDIA. *F-score*, sections "Definition" and "Macro F1".
       https://en.wikipedia.org/wiki/F-score
    """
    return _average_score(
        array_y,
        array_y_predicted=array_y_predicted,
        str_average=str_average,
        int_positive_label=int_positive_label,
        fn_terms=lambda cls_counts: (
            2 * cls_counts.int_hits,
            cls_counts.int_predicted + cls_counts.int_actual,
        ),
    )


@type_checker
def _count_wins(list_pairs: list[tuple[float, bool]]) -> int:
    """Return twice the Mann-Whitney U of the positives in score-sorted ``(score, flag)`` pairs.

    Twice, so that a tie (half a win) stays an integer and the count is exact.
    """
    int_negatives_below = 0
    int_double_wins = 0
    for _, iter_tied in groupby(list_pairs, key=itemgetter(0)):
        list_flags = [bool_positive for _, bool_positive in iter_tied]
        int_positives = sum(list_flags)
        int_negatives = len(list_flags) - int_positives
        int_double_wins += int_positives * (2 * int_negatives_below + int_negatives)
        int_negatives_below += int_negatives
    return int_double_wins


@type_checker
def _flag_positives(list_y: list[float], *, int_positive_label: int) -> list[bool]:
    """Return which observations are positive, for exactly two observed classes."""
    set_labels = set(list_y)
    if len(set_labels) != INT_BINARY_CLASSES or int_positive_label not in set_labels:
        raise ValueError(
            "ROC AUC needs exactly two classes in array_y, one of them int_positive_label"
        )
    return [float_label == int_positive_label for float_label in list_y]


@type_checker
def roc_auc_score(
    array_y: ArrayLike, *, array_y_score: ArrayLike, int_positive_label: int = 1
) -> float:
    r"""Return the area under the ROC curve from the Mann-Whitney U statistic [1]_.

    Parameters
    ----------
    array_y : ArrayLike
        The true class labels: whole numbers of exactly two classes.
    array_y_score : ArrayLike
        A finite score per observation; a higher one means more likely positive.
    int_positive_label : int, optional
        The positive class.

    Returns
    -------
    float
        :math:`U / (n_+ n_-)`: the share of (positive, negative) pairs where the positive
        scores higher, a tie counting one half.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional or not finite, the lengths differ, the labels
        are not whole numbers, or they are not two classes including ``int_positive_label``.

    Notes
    -----
    The scores are sorted once, so the cost is O(n log n). ``sklearn.metrics.roc_auc_score``
    takes the larger label as positive; here it is ``int_positive_label``, 1 by default.

    References
    ----------
    .. [1] WIKIPEDIA. *Mann-Whitney U test*, sections "Area-under-curve (AUC) statistic for
       ROC curves" and "Calculations".
       https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test
    """
    list_y = _as_labels(array_y)
    list_score = as_sample(array_y_score).tolist()
    _require_same_length(list_y, list_second=list_score)
    list_positive = _flag_positives(list_y, int_positive_label=int_positive_label)
    int_positives = sum(list_positive)
    int_double_wins = _count_wins(sorted(zip(list_score, list_positive, strict=True)))
    return int_double_wins / (2 * int_positives * (len(list_y) - int_positives))


@type_checker
def _count_pairs(iter_sizes: Iterable[int]) -> int:
    """Return how many pairs of observations fall inside one of the groups."""
    return sum(comb(int_size, 2) for int_size in iter_sizes)


@type_checker
def adjusted_rand_score(array_sample_1: ArrayLike, *, array_sample_2: ArrayLike) -> float:
    r"""Return the adjusted Rand index of two clusterings of the same observations [1]_.

    Parameters
    ----------
    array_sample_1 : ArrayLike
        The cluster label of each observation, as whole numbers.
    array_sample_2 : ArrayLike
        The labels of the other clustering, same length.

    Returns
    -------
    float
        1 for the same partition, whatever the label names; about 0 for independent ones; it
        can be negative.

    Raises
    ------
    ValueError
        If an input is empty, not one-dimensional, not made of whole numbers, or the lengths
        differ.

    Notes
    -----
    With the pair counts :math:`a_i`, :math:`b_j` of the two clusterings and :math:`n_{ij}` of
    their contingency table [1]_:

    .. math::

        ARI = \frac{\sum_{ij}\binom{n_{ij}}{2} - E}
        {\frac12\left[\sum_i\binom{a_i}{2} + \sum_j\binom{b_j}{2}\right] - E},\qquad
        E = \sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2} \Big/ \binom{n}{2}

    The counts are exact integers, divided once. The denominator vanishes only when both
    clusterings are one single group, or both all singletons; they are then identical and the
    result is 1, as in scikit-learn.

    References
    ----------
    .. [1] WIKIPEDIA. *Rand index*, section "Adjusted Rand index".
       https://en.wikipedia.org/wiki/Rand_index
    """
    list_first, list_second = _as_label_pair(array_sample_1, array_second=array_sample_2)
    int_both = _count_pairs(Counter(zip(list_first, list_second, strict=True)).values())
    int_first = _count_pairs(Counter(list_first).values())
    int_second = _count_pairs(Counter(list_second).values())
    int_total = comb(len(list_first), 2)
    int_denominator = (int_first + int_second) * int_total - 2 * int_first * int_second
    if int_denominator == 0:
        return 1.0
    return 2 * (int_both * int_total - int_first * int_second) / int_denominator
