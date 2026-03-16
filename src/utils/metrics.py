"""
Evaluation Metrics for Multi-label Classification

Includes:
- Sample-based metrics (exact match, hamming)
- Label-based metrics (micro/macro F1)
- Per-label analysis
- Confusion matrix utilities
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    hamming_loss,
    classification_report,
    multilabel_confusion_matrix,
)

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import TOPICS, NUM_LABELS


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive multi-label classification metrics

    Args:
        predictions: (num_samples, num_labels) - Probabilities or binary
        labels: (num_samples, num_labels) - Binary ground truth
        threshold: Threshold for converting probabilities to binary

    Returns:
        Dictionary with all metrics
    """
    # Convert to binary if probabilities
    if predictions.max() <= 1.0 and predictions.min() >= 0.0:
        if not np.all((predictions == 0) | (predictions == 1)):
            preds_binary = (predictions >= threshold).astype(int)
        else:
            preds_binary = predictions.astype(int)
    else:
        preds_binary = predictions.astype(int)

    labels_binary = labels.astype(int)

    # Sample-based metrics
    exact_match = accuracy_score(labels_binary, preds_binary)
    hamming = hamming_loss(labels_binary, preds_binary)

    # Label-based metrics
    micro_f1 = f1_score(labels_binary, preds_binary, average='micro', zero_division=0)
    macro_f1 = f1_score(labels_binary, preds_binary, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels_binary, preds_binary, average='weighted', zero_division=0)
    samples_f1 = f1_score(labels_binary, preds_binary, average='samples', zero_division=0)

    micro_precision = precision_score(labels_binary, preds_binary, average='micro', zero_division=0)
    macro_precision = precision_score(labels_binary, preds_binary, average='macro', zero_division=0)

    micro_recall = recall_score(labels_binary, preds_binary, average='micro', zero_division=0)
    macro_recall = recall_score(labels_binary, preds_binary, average='macro', zero_division=0)

    return {
        # Sample-based
        "exact_match_ratio": exact_match,
        "hamming_loss": hamming,
        "samples_f1": samples_f1,

        # Micro (global)
        "micro_f1": micro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,

        # Macro (per-label average)
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,

        # Weighted
        "weighted_f1": weighted_f1,
    }


def compute_per_label_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute metrics for each label separately

    Args:
        predictions: (num_samples, num_labels)
        labels: (num_samples, num_labels)
        threshold: Threshold for binary conversion
        label_names: Names for each label

    Returns:
        Dictionary mapping label name to metrics
    """
    if label_names is None:
        label_names = TOPICS

    # Convert to binary
    if not np.all((predictions == 0) | (predictions == 1)):
        preds_binary = (predictions >= threshold).astype(int)
    else:
        preds_binary = predictions.astype(int)

    labels_binary = labels.astype(int)

    # Per-label metrics
    per_label = {}

    for i, name in enumerate(label_names):
        y_true = labels_binary[:, i]
        y_pred = preds_binary[:, i]

        # Skip if no positive samples
        if y_true.sum() == 0 and y_pred.sum() == 0:
            per_label[name] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
                "predicted": 0,
            }
            continue

        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_label[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(y_true.sum()),
            "predicted": int(y_pred.sum()),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }

    return per_label


def compute_optimal_thresholds(
    predictions: np.ndarray,
    labels: np.ndarray,
    search_range: Tuple[float, float] = (0.3, 0.7),
    num_steps: int = 20,
) -> Tuple[List[float], Dict[str, float]]:
    """
    Find optimal threshold for each label to maximize F1

    Args:
        predictions: (num_samples, num_labels) - Probabilities
        labels: (num_samples, num_labels) - Binary
        search_range: Range of thresholds to search
        num_steps: Number of threshold values to try

    Returns:
        Tuple of (optimal thresholds per label, best metrics)
    """
    thresholds = np.linspace(search_range[0], search_range[1], num_steps)
    optimal_thresholds = []

    for i in range(predictions.shape[1]):
        best_f1 = 0
        best_threshold = 0.5

        for t in thresholds:
            y_pred = (predictions[:, i] >= t).astype(int)
            y_true = labels[:, i].astype(int)

            if y_true.sum() == 0:
                continue

            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t

        optimal_thresholds.append(best_threshold)

    # Compute metrics with optimal thresholds
    optimal_preds = np.zeros_like(predictions)
    for i, t in enumerate(optimal_thresholds):
        optimal_preds[:, i] = (predictions[:, i] >= t).astype(int)

    metrics = compute_metrics(optimal_preds, labels)

    return optimal_thresholds, metrics


def get_multilabel_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    Get confusion matrix for each label

    Args:
        predictions: (num_samples, num_labels)
        labels: (num_samples, num_labels)
        threshold: Threshold for binary conversion

    Returns:
        (num_labels, 2, 2) confusion matrices
    """
    if not np.all((predictions == 0) | (predictions == 1)):
        preds_binary = (predictions >= threshold).astype(int)
    else:
        preds_binary = predictions.astype(int)

    return multilabel_confusion_matrix(labels, preds_binary)


def print_classification_report(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    label_names: Optional[List[str]] = None,
):
    """
    Print detailed classification report
    """
    import sys
    # Handle Vietnamese encoding on Windows console
    if sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    if label_names is None:
        label_names = TOPICS

    if not np.all((predictions == 0) | (predictions == 1)):
        preds_binary = (predictions >= threshold).astype(int)
    else:
        preds_binary = predictions.astype(int)

    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT")
    print("=" * 80)

    # Overall metrics
    metrics = compute_metrics(predictions, labels, threshold)
    print(f"\nOverall Metrics:")
    print(f"  Micro F1:      {metrics['micro_f1']:.4f}")
    print(f"  Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1:   {metrics['weighted_f1']:.4f}")
    print(f"  Samples F1:    {metrics['samples_f1']:.4f}")
    print(f"  Exact Match:   {metrics['exact_match_ratio']:.4f}")
    print(f"  Hamming Loss:  {metrics['hamming_loss']:.4f}")

    # Per-label metrics
    per_label = compute_per_label_metrics(predictions, labels, threshold, label_names)

    print(f"\nPer-label Metrics:")
    print("-" * 80)
    print(f"{'Label':<40} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("-" * 80)

    for name in label_names:
        m = per_label[name]
        print(f"{name:<40} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>8}")

    print("-" * 80)


class MetricsTracker:
    """
    Track metrics during training
    """

    def __init__(self):
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "micro_f1": [],
            "macro_f1": [],
            "samples_f1": [],
        }
        self.best_metrics = {
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "epoch": 0,
        }

    def update(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        predictions: np.ndarray,
        labels: np.ndarray,
    ):
        """Update tracker with new epoch results"""
        metrics = compute_metrics(predictions, labels)

        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["micro_f1"].append(metrics["micro_f1"])
        self.history["macro_f1"].append(metrics["macro_f1"])
        self.history["samples_f1"].append(metrics["samples_f1"])

        # Track best
        if metrics["micro_f1"] > self.best_metrics["micro_f1"]:
            self.best_metrics["micro_f1"] = metrics["micro_f1"]
            self.best_metrics["macro_f1"] = metrics["macro_f1"]
            self.best_metrics["epoch"] = epoch

        return metrics

    def get_best(self) -> Dict:
        """Get best metrics"""
        return self.best_metrics

    def print_epoch_summary(self, epoch: int, metrics: Dict):
        """Print epoch summary"""
        print(f"\nEpoch {epoch}:")
        print(f"  Train Loss: {self.history['train_loss'][-1]:.4f}")
        print(f"  Val Loss:   {self.history['val_loss'][-1]:.4f}")
        print(f"  Micro F1:   {metrics['micro_f1']:.4f}")
        print(f"  Macro F1:   {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    # Test metrics
    print("Testing Metrics Module")
    print("=" * 50)

    # Create dummy predictions and labels
    np.random.seed(42)
    num_samples = 100
    num_labels = NUM_LABELS

    # Random predictions (probabilities)
    predictions = np.random.rand(num_samples, num_labels)

    # Random labels (binary)
    labels = np.random.randint(0, 2, size=(num_samples, num_labels))

    # Compute metrics
    metrics = compute_metrics(predictions, labels, threshold=0.5)
    print("\nOverall Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Per-label metrics
    per_label = compute_per_label_metrics(predictions, labels)
    print(f"\nPer-label F1 (first 5):")
    for i, (name, m) in enumerate(list(per_label.items())[:5]):
        print(f"  {name}: {m['f1']:.4f} (support={m['support']})")

    # Optimal thresholds
    opt_thresholds, opt_metrics = compute_optimal_thresholds(predictions, labels)
    print(f"\nOptimal thresholds found!")
    print(f"  Micro F1 improved: {metrics['micro_f1']:.4f} -> {opt_metrics['micro_f1']:.4f}")

    # Print full report
    print_classification_report(predictions, labels)
