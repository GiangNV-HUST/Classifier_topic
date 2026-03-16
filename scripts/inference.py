"""
Inference Script for VNPT Topic Classifier

Usage:
    # Single inference
    python scripts/inference.py --model_path outputs/run_xxx/final_model.pt --input "conversation text"

    # Batch inference
    python scripts/inference.py --model_path outputs/run_xxx/final_model.pt --input_file data.json --output_file results.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

import torch
from transformers import AutoTokenizer

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL_CONFIG, TOPICS, NUM_LABELS
from src.data.dataset import SPECIAL_TOKENS, preprocess_chat_history, filter_customer_only, filter_no_bot
from src.models.classifier import VNPTClassifier, VNPTClassifierWithContrastive
from src.utils.keywords import extract_keyword_features
from src.utils.postprocess import apply_postprocess_rules


def parse_args():
    parser = argparse.ArgumentParser(description="VNPT Topic Classifier Inference")

    # Model
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer (default: same as model)")
    parser.add_argument("--use_contrastive", action="store_true", help="Model uses contrastive learning")
    parser.add_argument("--use_label_aware", action="store_true", help="Model uses Label-Aware Head")
    parser.add_argument("--customer_only", action="store_true", help="Only use [KH] messages")
    parser.add_argument("--no_bot", action="store_true", help="Keep [KH]+[TVV], remove [BOT]")
    parser.add_argument("--use_keyword_features", action="store_true", help="Use keyword features (must match training)")
    parser.add_argument("--use_postprocess", action="store_true", help="Apply post-processing rules to adjust probabilities")
    parser.add_argument("--use_xgboost_stacking", action="store_true", help="Use XGBoost stacking on top of PhoBERT")
    parser.add_argument("--xgb_model_dir", type=str, default=None, help="Directory containing XGBoost models (xgb_label_*.json)")

    # Input
    parser.add_argument("--input", type=str, default=None, help="Single conversation text")
    parser.add_argument("--input_file", type=str, default=None, help="JSON file with conversations")

    # Output
    parser.add_argument("--output_file", type=str, default=None, help="Output JSON file")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--thresholds_path", type=str, default=None, help="Path to optimal_thresholds.pt for per-label thresholds")

    # Misc
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=16)

    return parser.parse_args()


def load_model(
    model_path: str,
    tokenizer_path: Optional[str],
    use_contrastive: bool,
    device: str,
    use_label_aware: bool = False,
    use_keyword_features: bool = False,
):
    """Load model and tokenizer"""
    model_path = Path(model_path)

    # Load checkpoint to read config
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    ckpt_config = checkpoint.get("config", {})

    # Use encoder_name from checkpoint if available, else fallback to config
    encoder_name = ckpt_config.get("encoder_name", MODEL_CONFIG.encoder_name)

    # Auto-detect use_keyword_features from checkpoint config
    if not use_keyword_features:
        use_keyword_features = ckpt_config.get("use_keyword_features", False)

    # Determine tokenizer path
    if tokenizer_path is None:
        tokenizer_path = model_path.parent / "tokenizer"
        if not tokenizer_path.exists():
            tokenizer_path = encoder_name

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    tokenizer.add_tokens(SPECIAL_TOKENS)

    # Load model with correct architecture
    if use_contrastive:
        model = VNPTClassifierWithContrastive(
            use_gradient_checkpointing=False,
            use_label_aware=use_label_aware,
            use_keyword_features=use_keyword_features,
            tokenizer=tokenizer if use_label_aware else None,
            encoder_name=encoder_name,
            device=device,
        )
    else:
        model = VNPTClassifier(
            use_gradient_checkpointing=False,
            use_label_aware=use_label_aware,
            use_keyword_features=use_keyword_features,
            tokenizer=tokenizer if use_label_aware else None,
            encoder_name=encoder_name,
            device=device,
        )

    # Resize embeddings for special tokens
    model.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    # Load weights
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model, tokenizer


def load_xgboost_models(xgb_model_dir: str) -> list:
    """Load 14 XGBClassifier models from directory."""
    from xgboost import XGBClassifier

    model_dir = Path(xgb_model_dir)
    models = []
    for i in range(NUM_LABELS):
        model_path = model_dir / f"xgb_label_{i}.json"
        if not model_path.exists():
            raise FileNotFoundError(f"XGBoost model not found: {model_path}")
        xgb_model = XGBClassifier()
        xgb_model.load_model(str(model_path))
        models.append(xgb_model)
    return models


def predict_single(
    model,
    tokenizer,
    conversation: str,
    threshold,
    device: str,
    customer_only: bool = False,
    no_bot: bool = False,
    use_keyword_features: bool = False,
    use_postprocess: bool = False,
    xgb_models: Optional[list] = None,
) -> Dict:
    """Predict topics for a single conversation using encoder only

    Args:
        threshold: float (single threshold) or list/np.ndarray (per-label thresholds)
    """
    import numpy as np
    # Preprocess (mask phone, OTP, etc.) to match training pipeline
    conversation = preprocess_chat_history(conversation)

    # Filter messages by mode (must match training mode)
    if customer_only:
        conversation = filter_customer_only(conversation)
    elif no_bot:
        conversation = filter_no_bot(conversation)

    # Tokenize
    encoding = tokenizer(
        conversation,
        max_length=MODEL_CONFIG.max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    # Move to device
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Extract keyword features if enabled
    keyword_tensor = None
    if use_keyword_features:
        keyword_feat = extract_keyword_features(conversation)
        keyword_tensor = torch.tensor([keyword_feat], dtype=torch.float).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, keyword_features=keyword_tensor)
        probs = outputs["probabilities"][0].cpu().numpy()

    # XGBoost stacking (before postprocess)
    if xgb_models is not None:
        # Always extract keyword features for XGBoost (independent of PhoBERT use_keyword_features)
        kw_feat = extract_keyword_features(conversation)
        xgb_features = np.concatenate([probs, kw_feat])
        stacked_probs = np.array([
            xgb_models[i].predict_proba(xgb_features.reshape(1, -1))[0, 1]
            for i in range(NUM_LABELS)
        ])
        probs = stacked_probs

    # Apply post-processing rules
    if use_postprocess:
        probs = apply_postprocess_rules(probs, conversation)

    # Get predictions (support per-label thresholds)
    if isinstance(threshold, (list, np.ndarray)):
        predictions = (probs >= np.array(threshold)).astype(int)
    else:
        predictions = (probs >= threshold).astype(int)

    # Build result
    predicted_topics = []
    for idx, (pred, prob) in enumerate(zip(predictions, probs)):
        if pred == 1:
            predicted_topics.append({
                "index": idx,
                "topic": TOPICS[idx],
                "confidence": float(prob),
            })

    return {
        "predictions": predictions.tolist(),
        "probabilities": probs.tolist(),
        "topics": predicted_topics,
        "num_topics": len(predicted_topics),
    }


def batch_predict(
    model,
    tokenizer,
    conversations: List[str],
    threshold,
    device: str,
    batch_size: int,
    customer_only: bool = False,
    no_bot: bool = False,
    use_keyword_features: bool = False,
    use_postprocess: bool = False,
    xgb_models: Optional[list] = None,
) -> List[Dict]:
    """Batch prediction using encoder

    Args:
        threshold: float (single threshold) or list/np.ndarray (per-label thresholds)
    """
    import numpy as np
    results = []

    # Convert to array for per-label comparison
    if isinstance(threshold, (list, np.ndarray)):
        threshold_arr = np.array(threshold)
    else:
        threshold_arr = threshold

    def _filter(text):
        text = preprocess_chat_history(text)
        if customer_only:
            text = filter_customer_only(text)
        elif no_bot:
            text = filter_no_bot(text)
        return text

    for i in tqdm(range(0, len(conversations), batch_size), desc="Predicting"):
        batch_convs = [_filter(c) for c in conversations[i:i + batch_size]]

        # Tokenize
        encoding = tokenizer(
            batch_convs,
            max_length=MODEL_CONFIG.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Move to device
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        # Extract keyword features if enabled
        keyword_tensor = None
        if use_keyword_features:
            keyword_feats = [extract_keyword_features(c) for c in batch_convs]
            keyword_tensor = torch.tensor(keyword_feats, dtype=torch.float).to(device)

        # Predict
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, keyword_features=keyword_tensor)
            probs = outputs["probabilities"].cpu().numpy()

        # XGBoost stacking per sample (before postprocess)
        if xgb_models is not None:
            for j in range(len(probs)):
                kw_feat = extract_keyword_features(batch_convs[j])
                xgb_feat = np.concatenate([probs[j], kw_feat])
                for k in range(NUM_LABELS):
                    probs[j, k] = xgb_models[k].predict_proba(xgb_feat.reshape(1, -1))[0, 1]

        # Apply post-processing rules per sample
        if use_postprocess:
            for j in range(len(probs)):
                probs[j] = apply_postprocess_rules(probs[j], batch_convs[j])

        # Process each sample
        for j, prob in enumerate(probs):
            predictions = (prob >= threshold_arr).astype(int)

            predicted_topics = []
            for idx, (pred, p) in enumerate(zip(predictions, prob)):
                if pred == 1:
                    predicted_topics.append({
                        "index": idx,
                        "topic": TOPICS[idx],
                        "confidence": float(p),
                    })

            results.append({
                "predictions": predictions.tolist(),
                "probabilities": prob.tolist(),
                "topics": predicted_topics,
                "num_topics": len(predicted_topics),
            })

    return results


def format_result(result: Dict, conversation: str = None) -> str:
    """Format result for display"""
    lines = []

    if conversation:
        lines.append("=" * 60)
        lines.append("CONVERSATION:")
        lines.append("-" * 60)
        # Truncate long conversations
        if len(conversation) > 500:
            lines.append(conversation[:500] + "...")
        else:
            lines.append(conversation)
        lines.append("")

    lines.append("-" * 60)
    lines.append(f"PREDICTED TOPICS ({result['num_topics']}):")
    lines.append("-" * 60)

    if result["topics"]:
        for topic in sorted(result["topics"], key=lambda x: x["confidence"], reverse=True):
            conf = topic["confidence"]
            lines.append(f"  [{topic['index']:2d}] {topic['topic']:<40} {conf:.2%}")
    else:
        lines.append("  No topics predicted")

    lines.append("=" * 60)

    return "\n".join(lines)


def main():
    args = parse_args()

    # Validate input
    if args.input is None and args.input_file is None:
        print("Error: Either --input or --input_file must be provided")
        sys.exit(1)

    print(f"Device: {args.device}")

    # Load per-label thresholds if provided
    threshold = args.threshold
    if args.thresholds_path:
        thresholds_data = torch.load(args.thresholds_path, map_location="cpu", weights_only=False)
        threshold = thresholds_data["thresholds"]
        print(f"Loaded per-label thresholds from: {args.thresholds_path}")
    else:
        # Auto-detect optimal_thresholds.pt next to model
        auto_path = Path(args.model_path).parent.parent / "optimal_thresholds.pt"
        if auto_path.exists():
            thresholds_data = torch.load(auto_path, map_location="cpu", weights_only=False)
            threshold = thresholds_data["thresholds"]
            print(f"Auto-loaded per-label thresholds from: {auto_path}")

    # Load model
    print(f"Loading model from: {args.model_path}")
    model, tokenizer = load_model(
        args.model_path,
        args.tokenizer_path,
        args.use_contrastive,
        args.device,
        use_label_aware=args.use_label_aware,
        use_keyword_features=args.use_keyword_features,
    )
    print("Model loaded successfully")

    # Load XGBoost stacking models if enabled
    xgb_models = None
    if args.use_xgboost_stacking:
        xgb_dir = args.xgb_model_dir
        if xgb_dir is None:
            xgb_dir = str(Path(args.model_path).parent.parent / "xgb_stacking")
        print(f"Loading XGBoost stacking models from: {xgb_dir}")
        xgb_models = load_xgboost_models(xgb_dir)
        print(f"Loaded {len(xgb_models)} XGBoost models")

        # Auto-load XGBoost-specific thresholds
        xgb_thresholds_path = Path(xgb_dir) / "xgb_thresholds.pt"
        if xgb_thresholds_path.exists():
            threshold = torch.load(xgb_thresholds_path, map_location="cpu", weights_only=False)["thresholds"]
            print(f"Auto-loaded XGBoost thresholds from: {xgb_thresholds_path}")

    # Single conversation
    if args.input:
        print("\n" + "=" * 60)
        print("SINGLE CONVERSATION PREDICTION")

        result = predict_single(model, tokenizer, args.input, threshold, args.device,
                                customer_only=args.customer_only, no_bot=args.no_bot,
                                use_keyword_features=args.use_keyword_features,
                                use_postprocess=args.use_postprocess,
                                xgb_models=xgb_models)

        print(format_result(result, args.input))

    # Batch from file
    if args.input_file:
        print("\n" + "=" * 60)
        print(f"BATCH PREDICTION from: {args.input_file}")

        # Load data
        with open(args.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Extract conversations
        if isinstance(data, list):
            if isinstance(data[0], dict) and "conversation" in data[0]:
                conversations = [d["conversation"] for d in data]
            else:
                conversations = data
        else:
            conversations = [data["conversation"]] if "conversation" in data else [data]

        print(f"Loaded {len(conversations)} conversations")

        # Predict
        results = batch_predict(model, tokenizer, conversations, threshold, args.device, args.batch_size,
                                customer_only=args.customer_only, no_bot=args.no_bot,
                                use_keyword_features=args.use_keyword_features,
                                use_postprocess=args.use_postprocess,
                                xgb_models=xgb_models)

        # Add results to data
        if isinstance(data, list) and isinstance(data[0], dict):
            for i, result in enumerate(results):
                data[i]["predicted_topics"] = result["topics"]
                data[i]["predicted_labels"] = result["predictions"]
                data[i]["probabilities"] = result.get("probabilities")

        # Save results
        if args.output_file:
            output_path = Path(args.output_file)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {output_path}")
        else:
            # Print summary
            print(f"\nPrediction Summary:")
            total_topics = sum(r["num_topics"] for r in results)
            print(f"  Total samples: {len(results)}")
            print(f"  Total predicted topics: {total_topics}")
            print(f"  Avg topics per sample: {total_topics / len(results):.2f}")

        # Print first few results
        print("\nSample Results (first 3):")
        for i, (conv, result) in enumerate(zip(conversations[:3], results[:3])):
            print(format_result(result, conv))

    print("\nInference completed!")


if __name__ == "__main__":
    main()
