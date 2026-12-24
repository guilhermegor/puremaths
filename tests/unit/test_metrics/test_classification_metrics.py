"""Classification metrics against scikit-learn and hand-counted values."""

from collections.abc import Iterator
from itertools import count, islice
import math

import numpy as np
import pytest
from sklearn import metrics

from puremaths.metrics.classification_metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


INT_CASES = 300
DICT_SECOND = {
    accuracy_score: "array_y_predicted",
    confusion_matrix: "array_y_predicted",
    precision_score: "array_y_predicted",
    recall_score: "array_y_predicted",
    f1_score: "array_y_predicted",
    roc_auc_score: "array_y_score",
    adjusted_rand_score: "array_sample_2",
}
LIST_AVERAGED = [precision_score, recall_score, f1_score]
LIST_LABEL_CASES = [
    (accuracy_score, metrics.accuracy_score, {}),
    (confusion_matrix, metrics.confusion_matrix, {}),
    (precision_score, metrics.precision_score, {"str_average": "macro"}),
    (precision_score, metrics.precision_score, {"str_average": "micro"}),
    (recall_score, metrics.recall_score, {"str_average": "macro"}),
    (recall_score, metrics.recall_score, {"str_average": "micro"}),
    (f1_score, metrics.f1_score, {"str_average": "macro"}),
    (f1_score, metrics.f1_score, {"str_average": "micro"}),
    (adjusted_rand_score, metrics.adjusted_rand_score, {}),
]


def _draw_label_pair(
    cls_generator: np.random.Generator, *, int_min_classes: int, int_max_classes: int
) -> tuple:
    """Return random true and predicted labels that agree in a random share of places."""
    int_classes = int(cls_generator.integers(int_min_classes, int_max_classes + 1))
    int_n = int(cls_generator.integers(5, 60))
    array_names = np.arange(int_classes) * int(cls_generator.integers(1, 4))
    array_y = cls_generator.choice(array_names, size=int_n)
    array_guess = cls_generator.choice(array_names, size=int_n)
    array_kept = cls_generator.random(int_n) < cls_generator.random()
    return array_y, np.where(array_kept, array_y, array_guess)


def _label_pairs(*, int_min_classes: int, int_max_classes: int) -> Iterator[tuple]:
    """Return an endless, reproducible stream of label pairs."""
    cls_generator = np.random.default_rng(seed=22)
    return (
        _draw_label_pair(
            cls_generator, int_min_classes=int_min_classes, int_max_classes=int_max_classes
        )
        for _ in count()
    )


def _has_every_class_in_both(tuple_pair: tuple) -> bool:
    """Return whether no precision or recall of the pair has a zero denominator."""
    return set(tuple_pair[0].tolist()) == set(tuple_pair[1].tolist())


def _average_of(str_average: str | None) -> dict[str, str]:
    """Return the keyword arguments scikit-learn needs for ``str_average``."""
    return {key: value for key, value in [("average", str_average)] if value is not None}


def _draw_score_case(cls_generator: np.random.Generator) -> tuple:
    """Return labels with a score that rises with the class, rounded to force ties."""
    array_y = cls_generator.integers(0, 2, size=int(cls_generator.integers(2, 80)))
    float_gain = cls_generator.random()
    array_score = array_y * float_gain + cls_generator.normal(size=array_y.size)
    return array_y, np.round(array_score, 1)


def _score_cases() -> Iterator[tuple]:
    """Return an endless, reproducible stream of scored cases."""
    cls_generator = np.random.default_rng(seed=23)
    return (_draw_score_case(cls_generator) for _ in count())


def _has_two_classes(tuple_case: tuple) -> bool:
    """Return whether the labels of the case hold both classes."""
    return len(set(tuple_case[0].tolist())) == 2


@pytest.mark.parametrize(("func", "fn_oracle", "dict_options"), LIST_LABEL_CASES)
def test_classification_metrics_generated_labels_match_oracle(
    *, func: object, fn_oracle: object, dict_options: dict
) -> None:
    """Exactly ``INT_CASES`` multiclass cases are compared, none skipped.

    Parameters
    ----------
    func : object
        Metric under test.
    fn_oracle : object
        The scikit-learn counterpart.
    dict_options : dict
        Averaging option, if any.
    """
    list_pairs = list(
        islice(
            filter(_has_every_class_in_both, _label_pairs(int_min_classes=2, int_max_classes=6)),
            INT_CASES,
        )
    )
    dict_oracle = _average_of(dict_options.get("str_average"))
    list_expected = [fn_oracle(y, guess, **dict_oracle) for y, guess in list_pairs]
    list_result = [
        func(y, **{DICT_SECOND[func]: guess}, **dict_options) for y, guess in list_pairs
    ]
    assert np.concatenate([np.ravel(value) for value in list_result]) == pytest.approx(
        np.concatenate([np.ravel(value) for value in list_expected]), rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize(
    ("func", "fn_oracle"),
    [
        (precision_score, metrics.precision_score),
        (recall_score, metrics.recall_score),
        (f1_score, metrics.f1_score),
    ],
)
def test_classification_metrics_generated_binary_labels_match_oracle(
    *, func: object, fn_oracle: object
) -> None:
    """The default binary average agrees on ``INT_CASES`` two-class cases.

    Parameters
    ----------
    func : object
        Metric under test.
    fn_oracle : object
        The scikit-learn counterpart.
    """
    iter_defined = filter(
        _has_every_class_in_both, _label_pairs(int_min_classes=2, int_max_classes=2)
    )
    list_pairs = [
        (np.minimum(y, 1), np.minimum(guess, 1)) for y, guess in islice(iter_defined, INT_CASES)
    ]
    list_expected = [fn_oracle(y, guess) for y, guess in list_pairs]
    list_result = [func(y, array_y_predicted=guess) for y, guess in list_pairs]
    assert list_result == pytest.approx(list_expected, rel=1e-12, abs=0.0)


def test_roc_auc_score_generated_scores_match_oracle() -> None:
    """Rank statistic and trapezoid rule agree on ``INT_CASES`` cases with ties."""
    list_cases = list(islice(filter(_has_two_classes, _score_cases()), INT_CASES))
    list_expected = [metrics.roc_auc_score(y, score) for y, score in list_cases]
    list_result = [roc_auc_score(y, array_y_score=score) for y, score in list_cases]
    assert list_result == pytest.approx(list_expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    ("list_score", "float_expected"),
    [
        ([1.0, 2.0, 3.0, 4.0], 1.0),
        ([4.0, 3.0, 2.0, 1.0], 0.0),
        ([7.0, 7.0, 7.0, 7.0], 0.5),
        ([1.0, 2.0, 2.0, 3.0], 0.875),
    ],
    ids=["perfect", "reversed", "all-tied", "one-tie"],
)
def test_roc_auc_score_counts_a_tie_as_half(
    *, list_score: list[float], float_expected: float
) -> None:
    """Hand-counted winning pairs.

    Parameters
    ----------
    list_score : list[float]
        Scores of two negatives then two positives.
    float_expected : float
        Share of pairs won.
    """
    assert roc_auc_score([0, 0, 1, 1], array_y_score=list_score) == float_expected


def test_roc_auc_score_positive_label_is_not_the_larger_one() -> None:
    """With labels 1 and 2 the positive is 1 by default, where scikit-learn takes 2."""
    list_y = [1, 1, 2, 2]
    list_score = [1.0, 2.0, 3.0, 4.0]
    assert [
        roc_auc_score(list_y, array_y_score=list_score),
        roc_auc_score(list_y, array_y_score=list_score, int_positive_label=np.int8(2)),
    ] == [0.0, 1.0]


@pytest.mark.parametrize(
    ("list_y", "int_positive_label"),
    [([1, 1], 1), ([0, 1, 2], 1), ([0, 2], 1)],
    ids=["one-class", "three-classes", "positive-absent"],
)
def test_roc_auc_score_needs_two_classes_with_the_positive(
    *, list_y: list[int], int_positive_label: int
) -> None:
    """One class, three classes or a missing positive have no AUC.

    Parameters
    ----------
    list_y : list[int]
        Labels.
    int_positive_label : int
        Positive class.
    """
    with pytest.raises(ValueError, match="two classes"):
        roc_auc_score(list_y, array_y_score=list_y, int_positive_label=int_positive_label)


def test_confusion_matrix_rows_are_true_classes_in_label_order() -> None:
    """A class that appears only in the predictions gets a row of zeros."""
    array_counts = confusion_matrix([5, -1, 5, 5], array_y_predicted=[5, 5, 9, -1])
    assert array_counts.tolist() == [[0, 1, 0], [1, 1, 1], [0, 0, 0]]


@pytest.mark.parametrize(
    ("func", "float_expected"),
    [(precision_score, 2 / 3), (f1_score, 5 / 9)],
)
def test_classification_metrics_class_only_predicted_scores_zero(
    *, func: object, float_expected: float
) -> None:
    """Class 2 is predicted and never observed: its precision and F1 are 0.

    Parameters
    ----------
    func : object
        Metric under test.
    float_expected : float
        Macro average over three classes.
    """
    float_result = func([0, 0, 1, 1], array_y_predicted=[0, 2, 1, 1], str_average="macro")
    assert float_result == pytest.approx(float_expected)


@pytest.mark.parametrize(
    ("func", "list_y", "list_predicted", "str_average"),
    [
        (precision_score, [0, 1], [0, 0], "binary"),
        (recall_score, [0, 0], [0, 1], "binary"),
        (precision_score, [0, 1, 2], [0, 1, 1], "macro"),
        (recall_score, [0, 0, 1], [0, 2, 1], "macro"),
    ],
    ids=["never-predicted", "never-observed", "macro-never-predicted", "macro-only-predicted"],
)
def test_classification_metrics_zero_denominator_raises(
    *, func: object, list_y: list[int], list_predicted: list[int], str_average: str
) -> None:
    """``0/0`` raises where scikit-learn warns and returns 0.

    Parameters
    ----------
    func : object
        Metric under test.
    list_y : list[int]
        True labels.
    list_predicted : list[int]
        Predicted labels.
    str_average : str
        Averaging option.
    """
    with pytest.raises(ValueError, match="zero denominator"):
        func(list_y, array_y_predicted=list_predicted, str_average=str_average)


def test_f1_score_positive_never_predicted_is_zero() -> None:
    """``2TP + FP + FN`` is not zero there, so the score is defined."""
    assert f1_score([0, 1], array_y_predicted=[0, 0]) == 0.0


@pytest.mark.parametrize(
    ("list_y", "int_positive_label"),
    [([0, 1, 2], 1), ([0, 0], 1), ([0, 1], 7)],
    ids=["three-classes", "positive-absent", "unknown-positive"],
)
@pytest.mark.parametrize("func", LIST_AVERAGED)
def test_classification_metrics_binary_average_invalid_classes_raises(
    *, func: object, list_y: list[int], int_positive_label: int
) -> None:
    """Binary averaging needs at most two classes, one of them positive.

    Parameters
    ----------
    func : object
        Metric under test.
    list_y : list[int]
        Labels.
    int_positive_label : int
        Positive class.
    """
    with pytest.raises(ValueError, match="binary averaging"):
        func(list_y, array_y_predicted=list_y, int_positive_label=int_positive_label)


@pytest.mark.parametrize("func", LIST_AVERAGED)
def test_classification_metrics_unknown_average_raises(func: object) -> None:
    """Only binary, macro and micro exist.

    Parameters
    ----------
    func : object
        Metric under test.
    """
    with pytest.raises(ValueError, match="str_average"):
        func([0, 1], array_y_predicted=[0, 1], str_average="weighted")


@pytest.mark.parametrize(
    "list_y",
    [[False, True, True], [0.0, 1.0, 1.0], np.array([0, 1, 1], dtype=np.int8), ["0", "1", "1"]],
    ids=["bool", "whole-float", "int8", "numeric-string"],
)
def test_classification_metrics_label_types_name_the_same_classes(list_y: object) -> None:
    """Booleans, whole floats, small integers and numeric strings are the classes 0 and 1.

    Parameters
    ----------
    list_y : object
        One spelling of the labels 0, 1, 1.
    """
    assert precision_score(list_y, array_y_predicted=[0, 1, 0]) == 1.0


@pytest.mark.parametrize(
    ("list_first", "list_second"),
    [
        ([], []),
        ([0, 1], [0]),
        ([[0, 1]], [[0, 1]]),
        ([0, math.nan], [0, 1]),
        ([0, 1], [0, math.inf]),
        ([0, 0.5], [0, 1]),
        ([0, 2**53], [0, 1]),
    ],
    ids=["empty", "lengths", "two-dimensional", "nan", "infinity", "fraction", "too-large"],
)
@pytest.mark.parametrize("func", list(DICT_SECOND))
def test_classification_metrics_invalid_input_raises(
    *, func: object, list_first: list, list_second: list
) -> None:
    """Empty, unequal, 2-D, non-finite, fractional and inexact labels are refused.

    Parameters
    ----------
    func : object
        Metric under test.
    list_first : list
        First input.
    list_second : list
        Second input.
    """
    with pytest.raises(ValueError, match="expected|same length|whole numbers"):
        func(list_first, **{DICT_SECOND[func]: list_second})


@pytest.mark.parametrize(
    ("list_first", "list_second"),
    [([1, 1, 2, 2], [9, 9, 4, 4]), ([1, 1, 1], [2, 2, 2]), ([1, 2, 3], [7, 8, 9]), ([1], [5])],
    ids=["renamed", "one-group", "singletons", "one-observation"],
)
def test_adjusted_rand_score_identical_partitions_give_one(
    *, list_first: list[int], list_second: list[int]
) -> None:
    """Label names do not matter, and the ``0/0`` partitions are identical ones.

    Parameters
    ----------
    list_first : list[int]
        One clustering.
    list_second : list[int]
        The same partition under other names.
    """
    assert adjusted_rand_score(list_first, array_sample_2=list_second) == 1.0


def test_adjusted_rand_score_can_be_negative() -> None:
    """Two crossed pairs agree less than chance."""
    assert adjusted_rand_score([0, 0, 1, 1], array_sample_2=[0, 1, 0, 1]) == -0.5
