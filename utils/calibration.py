"""Leakage-safe threshold calibration and binary NILM diagnostics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _clean_binary(targets, positive_scores):
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    scores = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    if targets.shape != scores.shape:
        raise ValueError("targets and positive_scores must have identical shape")
    valid = np.isfinite(scores) & np.isin(targets, (0, 1))
    return targets[valid], np.clip(scores[valid], 0.0, 1.0)


def binary_metrics(targets, positive_scores, threshold=0.5):
    """Return thresholded and ranking metrics for one binary task."""
    targets, scores = _clean_binary(targets, positive_scores)
    threshold = float(threshold)
    predictions = (scores >= threshold).astype(np.int64)
    result = {
        "samples": int(len(targets)),
        "off_samples": int((targets == 0).sum()),
        "on_samples": int((targets == 1).sum()),
        "threshold": threshold,
        "macro_f1": float("nan"),
        "positive_f1": float("nan"),
        "balanced_accuracy": float("nan"),
        "auroc": float("nan"),
        "average_precision": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "true_negative": 0,
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 0,
    }
    if not len(targets):
        return result
    result.update({
        "macro_f1": float(f1_score(
            targets, predictions, average="macro", labels=[0, 1],
            zero_division=0,
        )),
        "positive_f1": float(f1_score(
            targets, predictions, pos_label=1, zero_division=0,
        )),
        "precision": float(precision_score(
            targets, predictions, pos_label=1, zero_division=0,
        )),
        "recall": float(recall_score(
            targets, predictions, pos_label=1, zero_division=0,
        )),
    })
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    result.update({
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    })
    if len(np.unique(targets)) == 2:
        result["balanced_accuracy"] = float(
            balanced_accuracy_score(targets, predictions)
        )
        result["auroc"] = float(roc_auc_score(targets, scores))
        result["average_precision"] = float(
            average_precision_score(targets, scores)
        )
    return result


def select_macro_f1_threshold(targets, positive_scores, min_class_count=5,
                              default=0.5):
    """Select a deterministic macro-F1 threshold without a dense grid search.

    A threshold is considered only after a complete tied-score group, so the
    returned objective exactly matches ``score >= threshold``.  Insufficient
    class support returns the fixed threshold and an explicit invalid status.
    """
    targets, scores = _clean_binary(targets, positive_scores)
    off_count = int((targets == 0).sum())
    on_count = int((targets == 1).sum())
    base = {
        "threshold": float(default),
        "valid": False,
        "samples": int(len(targets)),
        "off_samples": off_count,
        "on_samples": on_count,
        "calibration_macro_f1": float("nan"),
    }
    if min(off_count, on_count) < int(min_class_count):
        base["reason"] = "insufficient_class_support"
        return base

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    cumulative_tp = np.cumsum(sorted_targets == 1)
    group_ends = np.flatnonzero(np.r_[
        sorted_scores[:-1] != sorted_scores[1:], True
    ])
    tp = cumulative_tp[group_ends].astype(np.float64)
    predicted_positive = (group_ends + 1).astype(np.float64)
    fp = predicted_positive - tp
    fn = float(on_count) - tp
    tn = float(off_count) - fp
    positive_f1 = np.divide(
        2.0 * tp, 2.0 * tp + fp + fn,
        out=np.zeros_like(tp), where=(2.0 * tp + fp + fn) > 0,
    )
    negative_f1 = np.divide(
        2.0 * tn, 2.0 * tn + fp + fn,
        out=np.zeros_like(tn), where=(2.0 * tn + fp + fn) > 0,
    )
    macro = 0.5 * (positive_f1 + negative_f1)

    # Include the all-negative decision.  The all-positive decision is already
    # represented by the final tied-score group.
    all_negative_macro = 0.5 * (2.0 * off_count / (2.0 * off_count + on_count))
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf),
                       sorted_scores[group_ends]]
    objectives = np.r_[all_negative_macro, macro]
    best_value = float(objectives.max())
    best = np.flatnonzero(np.isclose(objectives, best_value, atol=1e-12))
    # Prefer the least disruptive threshold when objectives tie.
    chosen = int(best[np.argmin(np.abs(thresholds[best] - float(default)))])
    base.update({
        "threshold": float(thresholds[chosen]),
        "valid": True,
        "calibration_macro_f1": best_value,
        "reason": "client_task_calibration",
    })
    return base
