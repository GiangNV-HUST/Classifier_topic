"""
Test Ensemble: Encoder (v1 best) + Local LLM (Qwen2.5)

Evaluates:
1. Encoder-only performance (baseline)
2. LLM-only performance
3. Hybrid ensemble performance

Usage:
    python scripts/test_ensemble.py \
        --model_path outputs/run_v1/run_xxx/final_model.pt \
        --data_path data/DataClean_Combined_grouped.xlsx \
        --llm_model hf_models/Qwen2.5-7B-Instruct \
        --num_samples 50
"""

import argparse
import sys
import time
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL_CONFIG, TOPICS, NUM_LABELS, TOPIC_SHORT_NAMES
from src.data.dataset import SPECIAL_TOKENS, load_data, stratified_split_multilabel, preprocess_chat_history, filter_customer_only
from src.models.classifier import VNPTClassifier


def parse_args():
    parser = argparse.ArgumentParser(description="Test Ensemble")
    parser.add_argument("--model_path", type=str, required=True, help="Encoder model checkpoint")
    parser.add_argument("--data_path", type=str, default="data/DataClean_Combined_grouped.xlsx", help="Excel data file")
    parser.add_argument("--encoder_name", type=str, default=MODEL_CONFIG.encoder_name, help="Encoder name/path")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of test samples to evaluate")
    parser.add_argument("--customer_only", action="store_true", help="Use customer-only text")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_file", type=str, default=None, help="Save detailed results to JSON")
    return parser.parse_args()


def load_test_data(data_path, num_samples=50):
    """Load test data using the same pipeline as training"""
    # Use the same load_data + stratified_split as training
    data = load_data(data_path)
    print(f"Loaded {len(data)} valid samples")

    # Use same stratified split as training (seed=42, 80/10/10)
    _, _, test_data = stratified_split_multilabel(data, seed=42)
    print(f"Test set: {len(test_data)} samples")

    # Limit samples
    if num_samples > 0 and num_samples < len(test_data):
        test_data = test_data[:num_samples]
        print(f"Using first {num_samples} samples")

    # Extract conversations and labels
    conversations = []
    labels = []

    for item in test_data:
        conversations.append(item["conversation"])
        labels.append(item["multi_hot"])

    return conversations, labels


def compute_metrics(all_preds, all_labels):
    """Compute classification metrics"""
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Micro metrics
    tp = ((all_preds == 1) & (all_labels == 1)).sum()
    fp = ((all_preds == 1) & (all_labels == 0)).sum()
    fn = ((all_preds == 0) & (all_labels == 1)).sum()

    micro_precision = tp / (tp + fp + 1e-8)
    micro_recall = tp / (tp + fn + 1e-8)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8)

    # Per-label metrics
    per_label = {}
    for i in range(NUM_LABELS):
        tp_i = ((all_preds[:, i] == 1) & (all_labels[:, i] == 1)).sum()
        fp_i = ((all_preds[:, i] == 1) & (all_labels[:, i] == 0)).sum()
        fn_i = ((all_preds[:, i] == 0) & (all_labels[:, i] == 1)).sum()
        support = all_labels[:, i].sum()

        prec = tp_i / (tp_i + fp_i + 1e-8) if (tp_i + fp_i) > 0 else 0
        rec = tp_i / (tp_i + fn_i + 1e-8) if (tp_i + fn_i) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec + 1e-8) if (prec + rec) > 0 else 0

        per_label[i] = {"precision": prec, "recall": rec, "f1": f1, "support": int(support)}

    # Macro F1
    macro_f1 = np.mean([v["f1"] for v in per_label.values()])

    return {
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
        "per_label": per_label,
    }


def print_metrics(metrics, title=""):
    """Print formatted metrics"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(f"  Micro Precision: {metrics['micro_precision']:.4f}")
    print(f"  Micro Recall:    {metrics['micro_recall']:.4f}")
    print(f"  Micro F1:        {metrics['micro_f1']:.4f}")
    print(f"  Macro F1:        {metrics['macro_f1']:.4f}")

    print(f"\n  {'Label':<20} {'Prec':>6} {'Recall':>6} {'F1':>6} {'Support':>8}")
    print(f"  {'-'*50}")
    for i, m in metrics["per_label"].items():
        if m["support"] > 0:
            print(f"  {TOPIC_SHORT_NAMES[i]:<20} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>8}")
    print(f"{'='*70}")


def eval_encoder_only(model, tokenizer, conversations, labels, device, threshold=0.5, customer_only=False):
    """Evaluate encoder-only predictions"""
    print("\n[1/3] Evaluating Encoder-only...")
    all_preds = []

    for conv in tqdm(conversations, desc="Encoder"):
        conv = preprocess_chat_history(conv)
        if customer_only:
            conv = filter_customer_only(conv)
        encoding = tokenizer(
            conv,
            max_length=MODEL_CONFIG.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = outputs["probabilities"][0].cpu().numpy()

        preds = (probs >= threshold).astype(int).tolist()
        all_preds.append(preds)

    return compute_metrics(all_preds, labels)


def main():
    args = parse_args()
    print("=" * 70)
    print("  VNPT Topic Classifier - Encoder Test")
    print("=" * 70)
    print(f"  Encoder model:  {args.model_path}")
    print(f"  Num samples:    {args.num_samples}")
    print(f"  Device:         {args.device}")

    # Load test data
    print("\nLoading test data...")
    conversations, labels = load_test_data(
        args.data_path,
        num_samples=args.num_samples,
    )

    # Load encoder model
    print("\nLoading encoder model...")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name)
    tokenizer.add_tokens(SPECIAL_TOKENS)
    model = VNPTClassifier(use_gradient_checkpointing=False)
    model.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    checkpoint = torch.load(args.model_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(args.device)
    model.eval()
    print("Encoder loaded.")

    results = {}

    # Encoder-only evaluation
    t0 = time.time()
    enc_metrics = eval_encoder_only(model, tokenizer, conversations, labels, args.device, customer_only=args.customer_only)
    enc_time = time.time() - t0
    enc_metrics["time_seconds"] = enc_time
    results["encoder_only"] = enc_metrics
    print_metrics(enc_metrics, "ENCODER-ONLY")
    print(f"  Time: {enc_time:.1f}s ({enc_time/len(conversations):.2f}s/sample)")

    # Save results
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nDetailed results saved to: {args.output_file}")


if __name__ == "__main__":
    main()
