import pytest
import torch

from sparsity_profiler.experiments import detection_agreement


def _det(boxes, labels, scores):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "scores": torch.tensor(scores, dtype=torch.float32),
    }


def test_identical_predictions_give_f1_one():
    ref = [_det([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 2], [0.9, 0.8])]
    f1, n = detection_agreement(ref, ref, 0.5)
    assert f1 == 1.0 and n == 2


def test_label_mismatch_and_missed_box():
    ref = [_det([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 2], [0.9, 0.8])]
    # first box right, second box has the wrong label
    pred = [_det([[0, 0, 10, 10], [20, 20, 30, 30]], [1, 3], [0.9, 0.8])]
    f1, _ = detection_agreement(pred, ref, 0.5)
    assert f1 == pytest.approx(0.5)  # P = R = 1/2


def test_one_prediction_cannot_match_two_refs():
    ref = [_det([[0, 0, 10, 10], [0, 0, 10, 10]], [1, 1], [0.9, 0.9])]
    pred = [_det([[0, 0, 10, 10]], [1], [0.9])]
    f1, _ = detection_agreement(pred, ref, 0.5)
    assert f1 == pytest.approx(2 * 1.0 * 0.5 / 1.5)


def test_empty_both_is_perfect_agreement():
    e = [_det([], [], [])]
    assert detection_agreement(e, e, 0.5)[0] == 1.0
