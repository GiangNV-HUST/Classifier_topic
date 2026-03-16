"""
Threshold Optimization: tìm threshold tối ưu cho từng label
thay vì dùng 0.5 cố định cho tất cả.

Sử dụng checkpoint đã train, chạy trên validation set,
tìm threshold maximize F1 cho từng label.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score

from config import NUM_LABELS, TOPIC_SHORT_NAMES, MODEL_CONFIG
from src.data.dataset import (
    load_data, stratified_split_multilabel,
    VNPTDataset, DataCollator, SPECIAL_TOKENS,
)
from src.models.classifier import VNPTClassifier
from src.utils.metrics import compute_metrics, compute_per_label_metrics


def collect_predictions(model, dataloader, device):
    """Collect all predictions and labels from dataloader"""
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = outputs["probabilities"]

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_probs), np.concatenate(all_labels)


def find_optimal_thresholds(probs, labels, search_range=(0.1, 0.9), num_steps=50):
    """Find optimal threshold per label to maximize per-label F1"""
    thresholds = np.linspace(search_range[0], search_range[1], num_steps)
    optimal = []

    for i in range(probs.shape[1]):
        best_f1 = -1
        best_t = 0.5

        y_true = labels[:, i].astype(int)
        if y_true.sum() == 0:
            optimal.append(0.5)
            continue

        for t in thresholds:
            y_pred = (probs[:, i] >= t).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t

        optimal.append(best_t)

    return optimal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_path", type=str, default="data/DataClean_Combined_grouped.xlsx")
    parser.add_argument("--encoder_name", type=str, default=MODEL_CONFIG.encoder_name)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--customer_only", action="store_true")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Save thresholds to JSON file")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Max length
    if args.max_length is not None:
        max_length = args.max_length
    elif args.customer_only:
        max_length = 1024
    else:
        max_length = MODEL_CONFIG.max_length

    # Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name)
    tokenizer.add_tokens(SPECIAL_TOKENS)

    # Data
    print("Loading data...")
    data = load_data(args.data_path)
    _, val_data, test_data = stratified_split_multilabel(data, 0.8, 0.1, 0.1, seed=42)

    val_dataset = VNPTDataset(val_data, tokenizer, max_length=max_length,
                               augment=False, customer_only=args.customer_only)
    test_dataset = VNPTDataset(test_data, tokenizer, max_length=max_length,
                                augment=False, customer_only=args.customer_only)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
    print("Loading model...")
    model = VNPTClassifier(
        encoder_name=args.encoder_name,
        num_labels=NUM_LABELS,
        use_gradient_checkpointing=False,
    )
    model.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device)
    model.eval()

    # ========================================
    # Step 1: Collect predictions on val set
    # ========================================
    print("\nCollecting predictions on validation set...")
    val_probs, val_labels = collect_predictions(model, val_loader, device)

    # ========================================
    # Step 2: Baseline metrics (threshold=0.5)
    # ========================================
    print("\n" + "=" * 70)
    print("BASELINE (threshold=0.5 for all labels)")
    print("=" * 70)

    baseline_metrics = compute_metrics(val_probs, val_labels, threshold=0.5)
    print(f"  Micro F1:  {baseline_metrics['micro_f1']:.4f}")
    print(f"  Macro F1:  {baseline_metrics['macro_f1']:.4f}")
    print(f"  Samples F1:{baseline_metrics['samples_f1']:.4f}")

    baseline_per_label = compute_per_label_metrics(val_probs, val_labels, threshold=0.5)

    # ========================================
    # Step 3: Find optimal thresholds on val
    # ========================================
    print("\nFinding optimal thresholds on validation set...")
    optimal_thresholds = find_optimal_thresholds(val_probs, val_labels)

    # Apply optimal thresholds
    opt_preds = np.zeros_like(val_probs)
    for i, t in enumerate(optimal_thresholds):
        opt_preds[:, i] = (val_probs[:, i] >= t).astype(int)

    opt_metrics = compute_metrics(opt_preds, val_labels)

    print("\n" + "=" * 70)
    print("OPTIMIZED THRESHOLDS (per-label)")
    print("=" * 70)
    print(f"  Micro F1:  {opt_metrics['micro_f1']:.4f}  (was {baseline_metrics['micro_f1']:.4f}, "
          f"Δ={opt_metrics['micro_f1'] - baseline_metrics['micro_f1']:+.4f})")
    print(f"  Macro F1:  {opt_metrics['macro_f1']:.4f}  (was {baseline_metrics['macro_f1']:.4f}, "
          f"Δ={opt_metrics['macro_f1'] - baseline_metrics['macro_f1']:+.4f})")
    print(f"  Samples F1:{opt_metrics['samples_f1']:.4f}  (was {baseline_metrics['samples_f1']:.4f}, "
          f"Δ={opt_metrics['samples_f1'] - baseline_metrics['samples_f1']:+.4f})")

    # Per-label comparison
    opt_per_label = compute_per_label_metrics(opt_preds, val_labels)

    print(f"\n  {'ID':>3}  {'Label':<18}  {'Thr':>5}  {'F1(0.5)':>8}  {'F1(opt)':>8}  {'Δ':>7}  {'Support':>8}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*5}  {'─'*8}  {'─'*8}  {'─'*7}  {'─'*8}")

    topic_names = TOPIC_SHORT_NAMES if len(TOPIC_SHORT_NAMES) == NUM_LABELS else [f"Label_{i}" for i in range(NUM_LABELS)]

    for i in range(NUM_LABELS):
        name = topic_names[i]
        full_name = list(baseline_per_label.keys())[i] if i < len(baseline_per_label) else name

        # Get metrics using full topic names (keys in per_label dicts)
        bl_keys = list(baseline_per_label.keys())
        opt_keys = list(opt_per_label.keys())

        bl_f1 = baseline_per_label[bl_keys[i]]["f1"] if i < len(bl_keys) else 0
        opt_f1 = opt_per_label[opt_keys[i]]["f1"] if i < len(opt_keys) else 0
        support = baseline_per_label[bl_keys[i]]["support"] if i < len(bl_keys) else 0
        delta = opt_f1 - bl_f1

        marker = " ✓" if delta > 0.01 else ""
        print(f"  {i:3d}  {name:<18}  {optimal_thresholds[i]:.3f}  {bl_f1:8.4f}  {opt_f1:8.4f}  {delta:+7.4f}{marker}")

    # ========================================
    # Step 4: Evaluate on test set
    # ========================================
    print("\n" + "=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)

    test_probs, test_labels = collect_predictions(model, test_loader, device)

    # Baseline on test
    test_baseline = compute_metrics(test_probs, test_labels, threshold=0.5)

    # Optimized on test
    test_opt_preds = np.zeros_like(test_probs)
    for i, t in enumerate(optimal_thresholds):
        test_opt_preds[:, i] = (test_probs[:, i] >= t).astype(int)
    test_opt = compute_metrics(test_opt_preds, test_labels)

    print(f"  {'Metric':<15}  {'Baseline':>10}  {'Optimized':>10}  {'Δ':>8}")
    print(f"  {'─'*15}  {'─'*10}  {'─'*10}  {'─'*8}")
    for metric in ['micro_f1', 'macro_f1', 'samples_f1', 'micro_precision', 'micro_recall']:
        bl = test_baseline[metric]
        op = test_opt[metric]
        print(f"  {metric:<15}  {bl:10.4f}  {op:10.4f}  {op - bl:+8.4f}")

    # ========================================
    # Step 5: Save thresholds
    # ========================================
    output_path = args.output or str(Path(args.checkpoint).parent / "optimal_thresholds.json")

    result = {
        "thresholds": {topic_names[i]: optimal_thresholds[i] for i in range(NUM_LABELS)},
        "thresholds_list": optimal_thresholds,
        "val_metrics_baseline": {k: float(v) for k, v in baseline_metrics.items()},
        "val_metrics_optimized": {k: float(v) for k, v in opt_metrics.items()},
        "test_metrics_baseline": {k: float(v) for k, v in test_baseline.items()},
        "test_metrics_optimized": {k: float(v) for k, v in test_opt.items()},
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\nThresholds saved to: {output_path}")
    print(f"\nThresholds: {[f'{t:.2f}' for t in optimal_thresholds]}")


if __name__ == "__main__":
    import os
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    main()
