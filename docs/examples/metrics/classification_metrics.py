"""Scores of a two-class classifier, a three-class one and a clustering."""

from puremaths.metrics.classification_metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


list_y = [0, 0, 0, 1, 1]
list_predicted = [0, 0, 1, 1, 0]
list_score = [0.1, 0.2, 0.7, 0.9, 0.4]

assert accuracy_score(list_y, array_y_predicted=list_predicted) == 0.6
assert confusion_matrix(list_y, array_y_predicted=list_predicted).tolist() == [[2, 1], [1, 1]]
assert precision_score(list_y, array_y_predicted=list_predicted) == 0.5
assert recall_score(list_y, array_y_predicted=list_predicted) == 0.5
assert f1_score(list_y, array_y_predicted=list_predicted) == 0.5
assert abs(roc_auc_score(list_y, array_y_score=list_score) - 5 / 6) < 1e-12

list_classes = [0, 1, 2, 2]
list_guess = [0, 1, 2, 1]

float_macro = recall_score(list_classes, array_y_predicted=list_guess, str_average="macro")

assert abs(float_macro - 5 / 6) < 1e-12
assert adjusted_rand_score([0, 0, 1, 1], array_sample_2=[7, 7, 3, 3]) == 1.0
