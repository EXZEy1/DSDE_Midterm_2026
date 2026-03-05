"""Threshold optimization and submission generation."""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import CFG


def optimize_thresholds(preds, labels, label_cols, clamp=False):
    """
    Find optimal prediction threshold for each class via grid search.

    Optionally clamp thresholds to [threshold_min, threshold_max] to prevent
    extreme values on rare classes (improves leaderboard generalization).
    """
    num_classes = len(label_cols)
    best_thresholds = np.full(num_classes, 0.5)
    best_f1s = np.zeros(num_classes)

    for i in range(num_classes):
        best_f1, best_t = 0, 0.5
        for t in CFG.threshold_range:
            binary = (preds[:, i] >= t).astype(int)
            if binary.sum() == 0:
                continue
            f1 = f1_score(labels[:, i], binary, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        best_thresholds[i] = best_t
        best_f1s[i] = best_f1

    raw_thresholds = best_thresholds.copy()
    if clamp:
        best_thresholds = np.clip(best_thresholds, CFG.threshold_min, CFG.threshold_max)
        for i in range(num_classes):
            binary = (preds[:, i] >= best_thresholds[i]).astype(int)
            best_f1s[i] = f1_score(labels[:, i], binary, zero_division=0)

    for i in range(num_classes):
        extra = ""
        if clamp and raw_thresholds[i] != best_thresholds[i]:
            extra = f" (clamped from {raw_thresholds[i]:.3f})"
        print(f"      {label_cols[i][:35]:>35s}: thr={best_thresholds[i]:.3f}, F1={best_f1s[i]:.4f}{extra}")

    macro_f1 = best_f1s.mean()
    print(f"\n      >>> Macro F1: {macro_f1:.4f}")
    return best_thresholds, macro_f1


def make_submission(test_df, test_probs, thresholds, label_cols, filename):
    """Generate submission CSV from probabilities and thresholds."""
    num_labels = len(label_cols)
    test_binary = np.zeros_like(test_probs, dtype=int)
    for i in range(num_labels):
        test_binary[:, i] = (test_probs[:, i] >= thresholds[i]).astype(int)

    submission = pd.DataFrame({"id": test_df["id"].values})
    for i, col in enumerate(label_cols):
        submission[col] = test_binary[:, i]

    path = os.path.join(CFG.output_dir, filename)
    submission.to_csv(path, index=False)
    print(f"  [{filename}]")
    print(f"    Thresholds: {np.round(thresholds, 3)}")
    print(f"    Preds/class: {test_binary.sum(axis=0)}")
