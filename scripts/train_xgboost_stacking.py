"""
XGBoost Stacking for VNPT Topic Classifier

Second-stage meta-learner that takes PhoBERT probabilities + keyword features
as input to improve classification on confusable label pairs.

Usage:
    python scripts/train_xgboost_stacking.py \
        --model_path outputs/run_xxx/checkpoints/best.pt \
        --no_bot --use_contrastive
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from xgboost import XGBClassifier

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL_CONFIG, NUM_LABELS, TOPICS, TOPIC_SHORT_NAMES
from src.data.dataset import VNPTDataset, DataCollator, create_data_splits
from src.utils.metrics import compute_metrics, compute_optimal_thresholds, print_classification_report
from scripts.inference import load_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train XGBoost Stacking on PhoBERT outputs")

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to PhoBERT best.pt checkpoint")
    parser.add_argument("--data_path", type=str, default="data/DataClean_Combined_FINAL.xlsx",
                        help="Path to data file (must match PhoBERT training data)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="XGBoost output dir (default: alongside PhoBERT model)")

    # PhoBERT model flags (must match training config)
    parser.add_argument("--use_keyword_features", action="store_true",
                        help="PhoBERT was trained with keyword features concat to CLS")
    parser.add_argument("--use_contrastive", action="store_true",
                        help="PhoBERT uses contrastive model architecture")
    parser.add_argument("--use_label_aware", action="store_true",
                        help="PhoBERT uses Label-Aware Head")
    parser.add_argument("--no_bot", action="store_true",
                        help="Keep [KH]+[TVV], remove [BOT] (must match training)")
    parser.add_argument("--customer_only", action="store_true",
                        help="Only use [KH] messages (must match training)")

    # XGBoost hyperparameters
    parser.add_argument("--n_estimators", type=int, default=300)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--xgb_learning_rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample_bytree", type=float, default=0.8)
    parser.add_argument("--spw_cap", type=float, default=10.0,
                        help="Max scale_pos_weight cap per label")

    # Training data source
    parser.add_argument("--use_train_data", action="store_true",
                        help="Use train+val combined for XGBoost training (more data, some leakage on train portion). "
                             "Default: val-only (no leakage but only ~800 samples)")

    # Misc
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42,
                        help="Must match PhoBERT training seed for same data split")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def generate_phobert_predictions(
    model, tokenizer, data_list, device,
    no_bot, customer_only, use_keyword_features,
    max_length, batch_size=32,
):
    """Generate PhoBERT probability predictions for a list of data dicts.

    Args:
        data_list: List[dict] from create_data_splits(), keys: conversation, multi_hot
        use_keyword_features: Whether PhoBERT was trained with keyword features
            (controls concat to CLS, NOT XGBoost keyword extraction)

    Returns:
        phobert_probs: (N, 14) sigmoid probabilities
        keyword_feats: (N, 14) binary keyword features (always extracted for XGBoost)
        labels: (N, 14) ground truth multi-hot
    """
    dataset = VNPTDataset(
        data=data_list,
        tokenizer=tokenizer,
        max_length=max_length,
        augment=False,
        customer_only=customer_only,
        no_bot=no_bot,
    )
    collator = DataCollator()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collator, num_workers=0)

    all_probs = []
    all_keywords = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating PhoBERT predictions"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # PhoBERT keyword concat — only if PhoBERT was trained with it
            kw_for_phobert = batch["keyword_features"].to(device) if use_keyword_features else None

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                keyword_features=kw_for_phobert,
            )

            all_probs.append(outputs["probabilities"].cpu().numpy())
            all_labels.append(batch["labels"].numpy())
            # Always extract keyword features for XGBoost input
            all_keywords.append(batch["keyword_features"].numpy())

    phobert_probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    keyword_feats = np.concatenate(all_keywords, axis=0)

    return phobert_probs, keyword_feats, labels


def train_xgboost_models(X_train, y_train, args):
    """Train 14 independent XGBClassifier models (one per label).

    Args:
        X_train: (N, 28) feature matrix
        y_train: (N, 14) multi-hot labels

    Returns:
        List of 14 trained XGBClassifier models
    """
    models = []
    for label_idx in range(NUM_LABELS):
        y_label = y_train[:, label_idx]

        n_pos = int(y_label.sum())
        n_neg = int((y_label == 0).sum())
        spw = n_neg / max(n_pos, 1)
        spw = min(spw, args.spw_cap)

        xgb_model = XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.xgb_learning_rate,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            scale_pos_weight=spw,
            eval_metric='logloss',
            random_state=args.seed,
            n_jobs=-1,
        )

        xgb_model.fit(X_train, y_label)
        models.append(xgb_model)

        print(f"  Label {label_idx:2d} ({TOPIC_SHORT_NAMES[label_idx]:12s}): "
              f"pos={n_pos:4d}, neg={n_neg:4d}, spw={spw:.2f}")

    return models


def predict_with_xgboost(xgb_models, X):
    """Generate stacked predictions from 14 XGBoost models.

    Args:
        xgb_models: List of 14 XGBClassifier
        X: (N, 28) feature matrix

    Returns:
        stacked_probs: (N, 14) probability predictions
    """
    stacked_probs = np.zeros((len(X), NUM_LABELS))
    for i, xgb_model in enumerate(xgb_models):
        stacked_probs[:, i] = xgb_model.predict_proba(X)[:, 1]
    return stacked_probs


def print_comparison(phobert_probs, stacked_probs, labels, phobert_opt_thresholds, stacked_opt_thresholds):
    """Print per-label F1 comparison between PhoBERT-only and PhoBERT+XGBoost."""
    from sklearn.metrics import f1_score

    # PhoBERT with optimal thresholds
    phobert_preds = np.zeros_like(phobert_probs)
    for i, t in enumerate(phobert_opt_thresholds):
        phobert_preds[:, i] = (phobert_probs[:, i] >= t).astype(int)

    # XGBoost with optimal thresholds
    stacked_preds = np.zeros_like(stacked_probs)
    for i, t in enumerate(stacked_opt_thresholds):
        stacked_preds[:, i] = (stacked_probs[:, i] >= t).astype(int)

    print(f"\n{'='*80}")
    print(f"{'Label':<5} {'Topic':<15} {'PhoBERT F1':>12} {'XGBoost F1':>12} {'Delta':>10} {'Support':>8}")
    print(f"{'-'*80}")

    phobert_f1s = []
    stacked_f1s = []

    for i in range(NUM_LABELS):
        p_f1 = f1_score(labels[:, i], phobert_preds[:, i], zero_division=0)
        s_f1 = f1_score(labels[:, i], stacked_preds[:, i], zero_division=0)
        delta = s_f1 - p_f1
        support = int(labels[:, i].sum())

        marker = ""
        if delta > 0.02:
            marker = " +"
        elif delta < -0.02:
            marker = " -"

        print(f"{i:<5} {TOPIC_SHORT_NAMES[i]:<15} {p_f1:>12.4f} {s_f1:>12.4f} {delta:>+10.4f}{marker:>3} {support:>8}")

        phobert_f1s.append(p_f1)
        stacked_f1s.append(s_f1)

    print(f"{'-'*80}")
    p_macro = np.mean(phobert_f1s)
    s_macro = np.mean(stacked_f1s)
    print(f"{'':5} {'Macro F1':<15} {p_macro:>12.4f} {s_macro:>12.4f} {s_macro - p_macro:>+10.4f}")
    print(f"{'='*80}")


def main():
    args = parse_args()
    print(f"Device: {args.device}")
    print(f"Seed: {args.seed}")

    # Determine output directory
    if args.output_dir is None:
        args.output_dir = str(Path(args.model_path).parent.parent / "xgb_stacking")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    # =========================================================================
    # Step 1: Load PhoBERT model
    # =========================================================================
    print(f"\nLoading PhoBERT model from: {args.model_path}")
    model, tokenizer = load_model(
        model_path=args.model_path,
        tokenizer_path=None,
        use_contrastive=args.use_contrastive,
        device=args.device,
        use_label_aware=args.use_label_aware,
        use_keyword_features=args.use_keyword_features,
    )
    print("PhoBERT model loaded.")

    # Determine max_length
    max_length = MODEL_CONFIG.max_length
    if args.customer_only or args.no_bot:
        max_length = min(1024, getattr(model.encoder.config, 'max_position_embeddings', 258) - 2)
    print(f"Max length: {max_length}")

    # =========================================================================
    # Step 2: Load & split data (same seed → same split as PhoBERT training)
    # =========================================================================
    print(f"\nLoading data from: {args.data_path}")
    train_data, val_data, test_data = create_data_splits(
        args.data_path,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=args.seed,
    )
    print(f"Data split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

    # =========================================================================
    # Step 3: Generate PhoBERT predictions
    # =========================================================================
    predict_kwargs = dict(
        device=args.device, no_bot=args.no_bot, customer_only=args.customer_only,
        use_keyword_features=args.use_keyword_features, max_length=max_length,
        batch_size=args.batch_size,
    )

    if args.use_train_data:
        print("\n[MODE] Using train+val combined for XGBoost training")
        print("  Note: PhoBERT predictions on train set are biased (seen during training)")
        print("  but keyword features are unbiased and more training data helps XGBoost.\n")

        print("Generating PhoBERT predictions on train set...")
        train_probs, train_keywords, train_labels = generate_phobert_predictions(
            model, tokenizer, train_data, **predict_kwargs)

        print("Generating PhoBERT predictions on val set...")
        val_probs, val_keywords, val_labels = generate_phobert_predictions(
            model, tokenizer, val_data, **predict_kwargs)

        # Combine train+val for XGBoost training
        xgb_train_probs = np.concatenate([train_probs, val_probs], axis=0)
        xgb_train_keywords = np.concatenate([train_keywords, val_keywords], axis=0)
        xgb_train_labels = np.concatenate([train_labels, val_labels], axis=0)

        print(f"Combined train+val: {xgb_train_probs.shape[0]} samples")
    else:
        print("\n[MODE] Using val-only for XGBoost training (no leakage)\n")

        print("Generating PhoBERT predictions on val set...")
        val_probs, val_keywords, val_labels = generate_phobert_predictions(
            model, tokenizer, val_data, **predict_kwargs)

        xgb_train_probs = val_probs
        xgb_train_keywords = val_keywords
        xgb_train_labels = val_labels

    print("Generating PhoBERT predictions on test set...")
    test_probs, test_keywords, test_labels = generate_phobert_predictions(
        model, tokenizer, test_data, **predict_kwargs)

    # =========================================================================
    # Step 4: Build feature matrices (28 features = 14 probs + 14 keywords)
    # =========================================================================
    X_train_xgb = np.concatenate([xgb_train_probs, xgb_train_keywords], axis=1)
    X_test = np.concatenate([test_probs, test_keywords], axis=1)
    y_train_xgb = xgb_train_labels
    y_test = test_labels

    # Also build val features for threshold optimization
    X_val = np.concatenate([val_probs, val_keywords], axis=1)

    print(f"\nFeature matrices: X_train_xgb={X_train_xgb.shape}, X_test={X_test.shape}")

    # =========================================================================
    # Step 5: Train 14 XGBClassifier models
    # =========================================================================
    print("\nTraining XGBoost models (one per label)...")
    xgb_models = train_xgboost_models(X_train_xgb, y_train_xgb, args)

    # =========================================================================
    # Step 6: Predict on test set
    # =========================================================================
    stacked_probs = predict_with_xgboost(xgb_models, X_test)

    # =========================================================================
    # Step 7: Evaluate and compare
    # =========================================================================
    print("\n" + "=" * 50)
    print("EVALUATION ON TEST SET")
    print("=" * 50)

    # PhoBERT-only: optimize thresholds on val set, apply to test
    phobert_opt_thresholds, _ = compute_optimal_thresholds(
        val_probs, val_labels, search_range=(0.2, 0.8), num_steps=30
    )
    phobert_test_preds = np.zeros_like(test_probs)
    for i, t in enumerate(phobert_opt_thresholds):
        phobert_test_preds[:, i] = (test_probs[:, i] >= t).astype(int)
    phobert_metrics = compute_metrics(phobert_test_preds, test_labels)

    print(f"\nPhoBERT-only (optimal thresholds):")
    print(f"  Micro F1: {phobert_metrics['micro_f1']:.4f}")
    print(f"  Macro F1: {phobert_metrics['macro_f1']:.4f}")
    print(f"  Samples F1: {phobert_metrics['samples_f1']:.4f}")
    print_classification_report(phobert_test_preds, test_labels, label_names=TOPICS)

    # XGBoost stacking: optimize thresholds on val set (always unbiased)
    val_stacked_probs = predict_with_xgboost(xgb_models, X_val)
    stacked_opt_thresholds, _ = compute_optimal_thresholds(
        val_stacked_probs, val_labels, search_range=(0.2, 0.8), num_steps=30
    )
    stacked_test_preds = np.zeros_like(stacked_probs)
    for i, t in enumerate(stacked_opt_thresholds):
        stacked_test_preds[:, i] = (stacked_probs[:, i] >= t).astype(int)
    stacked_metrics = compute_metrics(stacked_test_preds, test_labels)

    print(f"\nPhoBERT + XGBoost Stacking (optimal thresholds):")
    print(f"  Micro F1: {stacked_metrics['micro_f1']:.4f}")
    print(f"  Macro F1: {stacked_metrics['macro_f1']:.4f}")
    print(f"  Samples F1: {stacked_metrics['samples_f1']:.4f}")
    print_classification_report(stacked_test_preds, test_labels, label_names=TOPICS)

    # Per-label comparison
    print_comparison(test_probs, stacked_probs, test_labels,
                     phobert_opt_thresholds, stacked_opt_thresholds)

    # =========================================================================
    # Step 8: Save models
    # =========================================================================
    print(f"\nSaving XGBoost models to: {output_dir}")
    for i, xgb_model in enumerate(xgb_models):
        xgb_model.save_model(str(output_dir / f"xgb_label_{i}.json"))

    # Save stacking thresholds
    torch.save({
        "thresholds": stacked_opt_thresholds,
        "label_names": TOPICS,
    }, output_dir / "xgb_thresholds.pt")

    # Save metadata
    metadata = {
        "num_labels": NUM_LABELS,
        "feature_names": [f"prob_{i}" for i in range(14)] + [f"kw_{i}" for i in range(14)],
        "num_features": 28,
        "training_mode": "train+val" if args.use_train_data else "val-only",
        "training_samples": len(X_train_xgb),
        "test_samples": len(X_test),
        "phobert_model_path": str(args.model_path),
        "phobert_use_keyword_features": args.use_keyword_features,
        "phobert_use_contrastive": args.use_contrastive,
        "phobert_no_bot": args.no_bot,
        "xgb_hyperparams": {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "learning_rate": args.xgb_learning_rate,
            "subsample": args.subsample,
            "colsample_bytree": args.colsample_bytree,
            "spw_cap": args.spw_cap,
        },
        "phobert_macro_f1": float(phobert_metrics["macro_f1"]),
        "stacked_macro_f1": float(stacked_metrics["macro_f1"]),
        "improvement": float(stacked_metrics["macro_f1"] - phobert_metrics["macro_f1"]),
        "stacked_thresholds": [float(t) for t in stacked_opt_thresholds],
        "phobert_thresholds": [float(t) for t in phobert_opt_thresholds],
        "seed": args.seed,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {len(xgb_models)} XGBoost models + thresholds + metadata")
    print(f"Improvement: Macro F1 {phobert_metrics['macro_f1']:.4f} → {stacked_metrics['macro_f1']:.4f} "
          f"({stacked_metrics['macro_f1'] - phobert_metrics['macro_f1']:+.4f})")
    print("\nDone!")


if __name__ == "__main__":
    main()
