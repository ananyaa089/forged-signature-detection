import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from evaluate import compute_eer, compute_roc_auc  # noqa: E402


def test_eer_perfect_separation_is_zero():
    # genuine pairs (label=1) all have small distance, impostors (label=0) all large
    distances = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    labels = np.array([1, 1, 1, 0, 0, 0])
    eer, threshold = compute_eer(distances, labels)
    assert eer == 0.0
    assert 0.1 <= threshold < 0.9


def test_roc_auc_perfect_separation_is_one():
    distances = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    labels = np.array([1, 1, 1, 0, 0, 0])
    roc_auc, fpr, tpr = compute_roc_auc(distances, labels)
    assert roc_auc == 1.0


def test_eer_worst_case_overlap_is_high():
    # completely overlapping distributions -> EER should be close to 0.5
    distances = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    labels = np.array([1, 0, 1, 0, 1, 0])
    eer, threshold = compute_eer(distances, labels)
    assert eer > 0.3
