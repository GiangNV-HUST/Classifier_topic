"""
Training Script for VNPT Topic Classifier

Usage:
    python scripts/train.py
    python scripts/train.py --data_path data/DataClean_Combined_grouped.xlsx
    python scripts/train.py --data_path data/DataClean_Combined_grouped.xlsx --use_contrastive
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp.autocast_mode import autocast
from transformers import AutoTokenizer
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    MODEL_CONFIG,
    TRAINING_CONFIG,
    NUM_LABELS,
    TOPICS,
)
from src.data.dataset import VNPTDataset, DataCollator, create_data_splits, get_class_weights, SPECIAL_TOKENS
from src.models.classifier import VNPTClassifier, VNPTClassifierWithContrastive
from src.models.losses import CombinedLoss, AsymmetricFocalLoss, LabelSmoothingBCE, SupConLoss
from src.utils.postprocess import apply_postprocess_rules
from src.utils import (
    set_seed,
    setup_logging,
    EarlyStopping,
    CheckpointManager,
    get_scheduler,
    get_optimizer,
    compute_metrics,
    compute_optimal_thresholds,
    print_classification_report,
    count_parameters,
    format_time,
    AverageMeter,
    MetricsTracker,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train VNPT Topic Classifier")

    # Data
    parser.add_argument("--data_path", type=str, default="data/DataClean_Combined_FINAL.xlsx", help="Path to data file (JSON or Excel)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")

    # Model
    parser.add_argument("--encoder_name", type=str, default=MODEL_CONFIG.encoder_name)
    parser.add_argument("--use_contrastive", action="store_true", help="Use contrastive learning")
    parser.add_argument("--contrastive_weight", type=float, default=0.2, help="Weight for contrastive loss (default 0.2, BCE gets 1-weight)")
    parser.add_argument("--use_label_aware", action="store_true", help="Use Label-Aware Head (cosine similarity with label embeddings)")
    parser.add_argument("--use_keyword_features", action="store_true", help="Concat keyword match features to CLS embedding")
    parser.add_argument("--freeze_encoder_layers", type=int, default=0)

    # Training
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG.num_epochs)
    parser.add_argument("--batch_size", type=int, default=TRAINING_CONFIG.batch_size)
    parser.add_argument("--learning_rate", type=float, default=TRAINING_CONFIG.learning_rate)
    parser.add_argument("--weight_decay", type=float, default=TRAINING_CONFIG.weight_decay)
    parser.add_argument("--warmup_ratio", type=float, default=TRAINING_CONFIG.warmup_ratio)
    parser.add_argument("--gradient_accumulation", type=int, default=TRAINING_CONFIG.gradient_accumulation_steps)

    # Optimization
    parser.add_argument("--use_amp", action="store_true", help="Use automatic mixed precision")
    parser.add_argument("--max_grad_norm", type=float, default=TRAINING_CONFIG.max_grad_norm)
    parser.add_argument("--loss_type", type=str, default="bce", choices=["bce", "focal", "bce_smooth"],
                        help="Loss function: bce, focal, or bce_smooth (BCE with label smoothing)")
    parser.add_argument("--pos_weight_cap", type=float, default=5.0,
                        help="Max pos_weight clamp value (default 5, giảm để tránh over-penalize rare labels)")
    parser.add_argument("--label_smoothing", type=float, default=0.05,
                        help="Label smoothing epsilon for bce_smooth loss (default 0.05)")
    parser.add_argument("--scheduler_type", type=str, default="linear_warmup",
                        choices=["linear_warmup", "cosine_warmup", "cosine", "one_cycle"],
                        help="LR scheduler type")

    # Early stopping
    parser.add_argument("--patience", type=int, default=TRAINING_CONFIG.early_stopping_patience)

    # Data preprocessing
    parser.add_argument("--customer_only", action="store_true", help="Only use customer [KH] messages, ignore [BOT] and [TVV]")
    parser.add_argument("--no_bot", action="store_true", help="Keep [KH]+[TVV] messages, remove [BOT] greeting (recommended)")
    parser.add_argument("--max_length", type=int, default=None, help="Max token length (default: 1024 for customer_only, 4096 otherwise)")

    # Optimizer
    parser.add_argument("--encoder_lr_multiplier", type=float, default=0.3,
                        help="LR multiplier for encoder params (default 0.3, encoder LR = base_lr * multiplier)")

    # Misc
    parser.add_argument("--seed", type=int, default=TRAINING_CONFIG.seed)
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    # Auto-enable contrastive if weight > 0
    if args.contrastive_weight > 0:
        args.use_contrastive = True

    return args


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    criterion,
    device,
    use_amp=False,
    gradient_accumulation_steps=1,
    max_grad_norm=1.0,
    use_contrastive=False,
    use_keyword_features=False,
):
    """Train for one epoch"""
    model.train()
    loss_meter = AverageMeter()

    pbar = tqdm(dataloader, desc="Training")

    for step, batch in enumerate(pbar):
        # Move to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        keyword_features = batch["keyword_features"].to(device) if use_keyword_features and "keyword_features" in batch else None

        # Forward pass (bfloat16 autocast if use_amp=True, else float32)
        if use_amp:
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    keyword_features=keyword_features,
                )
                logits = outputs["logits"]

                if use_contrastive and "projections" in outputs:
                    loss_dict = criterion(logits, labels, outputs["projections"])
                else:
                    loss_dict = criterion(logits, labels)

                loss = loss_dict["loss"] / gradient_accumulation_steps

            loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

                if scheduler is not None:
                    scheduler.step()
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                keyword_features=keyword_features,
            )
            logits = outputs["logits"]

            if use_contrastive and "projections" in outputs:
                loss_dict = criterion(logits, labels, outputs["projections"])
            else:
                loss_dict = criterion(logits, labels)

            loss = loss_dict["loss"] / gradient_accumulation_steps
            loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

                if scheduler is not None:
                    scheduler.step()

        # Update meter
        loss_meter.update(loss_dict["loss"].item())
        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})

    # Flush remaining gradients from incomplete accumulation window
    if (step + 1) % gradient_accumulation_steps != 0:
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        if scheduler is not None:
            scheduler.step()

    return loss_meter.avg


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    criterion,
    device,
    use_contrastive=False,
    use_keyword_features=False,
):
    """Evaluate model"""
    model.eval()
    loss_meter = AverageMeter()

    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        keyword_features = batch["keyword_features"].to(device) if use_keyword_features and "keyword_features" in batch else None

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            keyword_features=keyword_features,
        )
        logits = outputs["logits"]
        probs = outputs["probabilities"]

        if use_contrastive and "projections" in outputs:
            loss_dict = criterion(logits, labels, outputs["projections"])
        else:
            loss_dict = criterion(logits, labels)

        loss_meter.update(loss_dict["loss"].item())

        all_preds.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = compute_metrics(all_preds, all_labels)
    metrics["loss"] = loss_meter.avg

    return metrics, all_preds, all_labels


def main():
    args = parse_args()

    # Setup
    set_seed(args.seed)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logging(str(output_dir / "logs"), "training")
    logger.info(f"Arguments: {args}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.encoder_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name)

    # Add special tokens (speaker + preprocessor tokens)
    tokenizer.add_tokens(SPECIAL_TOKENS)
    logger.info(f"Added {len(SPECIAL_TOKENS)} special tokens: {SPECIAL_TOKENS}")

    # Load data
    logger.info(f"Loading data from: {args.data_path}")
    train_data, val_data, test_data = create_data_splits(
        args.data_path,
        val_ratio=0.1,
        test_ratio=0.1,
    )
    logger.info(f"Data splits - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    # Determine max_length: default based on mode
    if args.max_length is not None:
        max_length = args.max_length
    elif args.customer_only or args.no_bot:
        max_length = 1024  # KH-only / KH+TVV texts are short (~50-250 tokens)
    else:
        max_length = MODEL_CONFIG.max_length
    logger.info(f"Using max_length={max_length}")

    # Create datasets
    if args.customer_only:
        logger.info("Mode: customer_only=True (chỉ dùng tin nhắn [KH])")
    elif args.no_bot:
        logger.info("Mode: no_bot=True (dùng tin nhắn [KH]+[TVV], bỏ [BOT])")
    train_dataset = VNPTDataset(
        train_data,
        tokenizer,
        max_length=max_length,
        augment=True,
        customer_only=args.customer_only,
        no_bot=args.no_bot,
    )
    val_dataset = VNPTDataset(
        val_data,
        tokenizer,
        max_length=max_length,
        customer_only=args.customer_only,
        no_bot=args.no_bot,
    )
    test_dataset = VNPTDataset(
        test_data,
        tokenizer,
        max_length=max_length,
        customer_only=args.customer_only,
        no_bot=args.no_bot,
    )

    # Create dataloaders
    collator = DataCollator()
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collator,
    )

    # Create model
    logger.info(f"Creating model (contrastive={args.use_contrastive}, label_aware={args.use_label_aware}, keyword_features={args.use_keyword_features})")
    if args.use_contrastive:
        model = VNPTClassifierWithContrastive(
            encoder_name=args.encoder_name,
            num_labels=NUM_LABELS,
            freeze_encoder_layers=args.freeze_encoder_layers,
            use_gradient_checkpointing=False,
            use_label_aware=args.use_label_aware,
            use_keyword_features=args.use_keyword_features,
            tokenizer=tokenizer if args.use_label_aware else None,
            device=device,
        )
    else:
        model = VNPTClassifier(
            encoder_name=args.encoder_name,
            num_labels=NUM_LABELS,
            freeze_encoder_layers=args.freeze_encoder_layers,
            use_gradient_checkpointing=False,
            use_label_aware=args.use_label_aware,
            use_keyword_features=args.use_keyword_features,
            tokenizer=tokenizer if args.use_label_aware else None,
            device=device,
        )

    # Resize embeddings for special tokens (mean_resizing=False to avoid unstable init)
    model.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    model.to(device)

    # Log parameter counts
    param_counts = count_parameters(model)
    logger.info(f"Model parameters: Total={param_counts['total']:,}, Trainable={param_counts['trainable']:,}")

    # Loss function
    logger.info(f"Loss type: {args.loss_type}")

    # Compute pos_weight for BCE-based losses
    label_counts = np.zeros(NUM_LABELS)
    for item in train_data:
        label_counts += np.array(item["multi_hot"])
    pos_weight = (len(train_data) - label_counts) / (label_counts + 1)
    pos_weight = np.clip(pos_weight, 1.0, args.pos_weight_cap)
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)
    logger.info(f"pos_weight range: {pos_weight_tensor.min():.1f} - {pos_weight_tensor.max():.1f} (cap={args.pos_weight_cap})")

    if args.loss_type == "bce":
        _pos_weight = pos_weight_tensor
        _supcon = SupConLoss() if args.use_contrastive else None
        _contrastive_weight = args.contrastive_weight

        class _BCEWrapper(torch.nn.Module):
            def forward(self, logits, labels, projections=None):
                bce = nn.functional.binary_cross_entropy_with_logits(
                    logits, labels, pos_weight=_pos_weight
                )
                if _supcon is not None and projections is not None:
                    con = _supcon(projections, labels)
                    loss = (1 - _contrastive_weight) * bce + _contrastive_weight * con
                    return {"loss": loss, "bce_loss": bce, "contrastive_loss": con}
                return {"loss": bce}

        criterion = _BCEWrapper()

    elif args.loss_type == "bce_smooth":
        logger.info(f"Label smoothing epsilon: {args.label_smoothing}")
        criterion = LabelSmoothingBCE(
            epsilon=args.label_smoothing,
            pos_weight=pos_weight_tensor,
        )

    elif args.loss_type == "focal":
        # Focal loss - gamma handles imbalance, no class_weights needed
        _contrastive_w = args.contrastive_weight if args.use_contrastive else 0.0
        criterion = CombinedLoss(
            class_weights=None,
            focal_weight=1.0 - _contrastive_w,
            contrastive_weight=_contrastive_w,
            gamma_pos=1.0,
            gamma_neg=4.0,
            focal_clip=0.05,
        )
        logger.info(f"Focal Loss: gamma_pos=1.0, gamma_neg=4.0, contrastive_weight={_contrastive_w}, no class_weights")

    # Optimizer
    optimizer = get_optimizer(
        model,
        optimizer_type="adamw",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        encoder_lr_multiplier=args.encoder_lr_multiplier,
    )

    # Scheduler - calculate total optimizer steps including flush at epoch end
    import math
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation)
    num_training_steps = steps_per_epoch * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    logger.info(f"Scheduler: {args.scheduler_type}, warmup_steps={num_warmup_steps}, total_steps={num_training_steps}")
    scheduler = get_scheduler(
        optimizer,
        scheduler_type=args.scheduler_type,
        num_training_steps=num_training_steps,
        num_warmup_steps=num_warmup_steps,
    )

    # Early stopping and checkpoint manager
    early_stopping = EarlyStopping(patience=args.patience, mode="max")
    checkpoint_manager = CheckpointManager(
        str(output_dir / "checkpoints"),
        max_checkpoints=3,
        mode="max",
    )

    # Metrics tracker
    metrics_tracker = MetricsTracker()

    # Training loop
    logger.info("Starting training...")

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch}/{args.epochs}")

        # Train
        train_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            use_amp=args.use_amp,
            gradient_accumulation_steps=args.gradient_accumulation,
            max_grad_norm=args.max_grad_norm,
            use_contrastive=args.use_contrastive,
            use_keyword_features=args.use_keyword_features,
        )

        # Evaluate
        val_metrics, val_preds, val_labels = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            use_contrastive=args.use_contrastive,
            use_keyword_features=args.use_keyword_features,
        )

        # Update tracker
        metrics_tracker.update(epoch, train_loss, val_metrics["loss"], val_preds, val_labels)
        metrics_tracker.print_epoch_summary(epoch, val_metrics)

        # Optimize thresholds on val set for better metric tracking
        opt_thresholds, opt_metrics = compute_optimal_thresholds(
            val_preds, val_labels, search_range=(0.2, 0.8), num_steps=20
        )
        val_macro_f1_opt = opt_metrics["macro_f1"]

        logger.info(f"Train Loss: {train_loss:.4f}")
        logger.info(f"Val Loss: {val_metrics['loss']:.4f}")
        logger.info(f"Val Micro F1: {val_metrics['micro_f1']:.4f}")
        logger.info(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        logger.info(f"Val Macro F1 (opt threshold): {val_macro_f1_opt:.4f}")

        # Save checkpoint (use optimized macro_f1 for best model selection)
        checkpoint_path = checkpoint_manager.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            score=val_macro_f1_opt,
            metrics=val_metrics,
            extra_info={
                "config": {
                    "encoder_name": args.encoder_name,
                    "max_length": max_length,
                    "num_labels": NUM_LABELS,
                    "use_label_aware": args.use_label_aware,
                    "customer_only": args.customer_only,
                    "no_bot": args.no_bot,
                },
            },
        )
        logger.info(f"Saved checkpoint: {checkpoint_path}")

        # Early stopping
        if early_stopping(val_macro_f1_opt):
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    # Load best model and evaluate on test
    logger.info("\n" + "="*50)
    logger.info("Evaluating best model on test set...")

    checkpoint_manager.load_best(model)

    # --- Optimize thresholds on val set ---
    logger.info("\nFinding optimal thresholds on validation set...")
    val_metrics_final, val_preds, val_labels = evaluate(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        use_contrastive=args.use_contrastive,
        use_keyword_features=args.use_keyword_features,
    )
    optimal_thresholds, val_opt_metrics = compute_optimal_thresholds(
        val_preds, val_labels, search_range=(0.2, 0.8), num_steps=30
    )

    logger.info("Optimal thresholds per label:")
    for i, (topic, t) in enumerate(zip(TOPICS, optimal_thresholds)):
        logger.info(f"  {topic[:55]:55s}: {t:.3f}")
    logger.info(f"Val Micro F1: 0.5(default)={val_metrics_final['micro_f1']:.4f} -> optimal={val_opt_metrics['micro_f1']:.4f}")
    logger.info(f"Val Macro F1: 0.5(default)={val_metrics_final['macro_f1']:.4f} -> optimal={val_opt_metrics['macro_f1']:.4f}")

    # --- Evaluate on test set ---
    test_metrics, test_preds, test_labels = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        use_contrastive=args.use_contrastive,
        use_keyword_features=args.use_keyword_features,
    )

    # Test with default threshold=0.5
    logger.info(f"\nTest Results (threshold=0.5):")
    logger.info(f"  Micro F1: {test_metrics['micro_f1']:.4f}")
    logger.info(f"  Macro F1: {test_metrics['macro_f1']:.4f}")
    logger.info(f"  Samples F1: {test_metrics['samples_f1']:.4f}")
    logger.info(f"  Exact Match: {test_metrics['exact_match_ratio']:.4f}")
    print_classification_report(test_preds, test_labels, label_names=TOPICS)

    # Test with optimal thresholds
    test_preds_opt = np.zeros_like(test_preds)
    for i, t in enumerate(optimal_thresholds):
        test_preds_opt[:, i] = (test_preds[:, i] >= t).astype(int)
    test_opt_metrics = compute_metrics(test_preds_opt, test_labels)

    logger.info(f"\nTest Results (optimal thresholds):")
    logger.info(f"  Micro F1: {test_opt_metrics['micro_f1']:.4f}")
    logger.info(f"  Macro F1: {test_opt_metrics['macro_f1']:.4f}")
    logger.info(f"  Samples F1: {test_opt_metrics['samples_f1']:.4f}")
    logger.info(f"  Exact Match: {test_opt_metrics['exact_match_ratio']:.4f}")
    print_classification_report(test_preds_opt, test_labels, label_names=TOPICS)

    # Log improvement
    logger.info(f"\nThreshold optimization improvement on test set:")
    logger.info(f"  Micro F1: {test_metrics['micro_f1']:.4f} -> {test_opt_metrics['micro_f1']:.4f} ({test_opt_metrics['micro_f1']-test_metrics['micro_f1']:+.4f})")
    logger.info(f"  Macro F1: {test_metrics['macro_f1']:.4f} -> {test_opt_metrics['macro_f1']:.4f} ({test_opt_metrics['macro_f1']-test_metrics['macro_f1']:+.4f})")

    # --- Test with postprocess rules + optimal thresholds ---
    logger.info(f"\n{'='*50}")
    logger.info("Applying postprocess rules on test set...")
    test_preds_pp = test_preds.copy()
    for idx in range(len(test_preds_pp)):
        text = test_data[idx].get("conversation", "")
        test_preds_pp[idx] = apply_postprocess_rules(test_preds_pp[idx], text)

    # Apply optimal thresholds after postprocess
    test_preds_pp_opt = np.zeros_like(test_preds_pp)
    for i, t in enumerate(optimal_thresholds):
        test_preds_pp_opt[:, i] = (test_preds_pp[:, i] >= t).astype(int)
    test_pp_metrics = compute_metrics(test_preds_pp_opt, test_labels)

    logger.info(f"\nTest Results (postprocess + optimal thresholds):")
    logger.info(f"  Micro F1: {test_pp_metrics['micro_f1']:.4f}")
    logger.info(f"  Macro F1: {test_pp_metrics['macro_f1']:.4f}")
    logger.info(f"  Samples F1: {test_pp_metrics['samples_f1']:.4f}")
    logger.info(f"  Exact Match: {test_pp_metrics['exact_match_ratio']:.4f}")
    print_classification_report(test_preds_pp_opt, test_labels, label_names=TOPICS)

    logger.info(f"\nPostprocess improvement (vs optimal thresholds only):")
    logger.info(f"  Micro F1: {test_opt_metrics['micro_f1']:.4f} -> {test_pp_metrics['micro_f1']:.4f} ({test_pp_metrics['micro_f1']-test_opt_metrics['micro_f1']:+.4f})")
    logger.info(f"  Macro F1: {test_opt_metrics['macro_f1']:.4f} -> {test_pp_metrics['macro_f1']:.4f} ({test_pp_metrics['macro_f1']-test_opt_metrics['macro_f1']:+.4f})")

    # Save optimal thresholds
    thresholds_path = output_dir / "optimal_thresholds.pt"
    torch.save({
        "thresholds": optimal_thresholds,
        "label_names": TOPICS,
    }, thresholds_path)
    logger.info(f"Optimal thresholds saved to: {thresholds_path}")

    # Final model is already saved as best.pt by CheckpointManager
    logger.info(f"Best model saved at: {output_dir / 'checkpoints' / 'best.pt'}")

    # Save tokenizer
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))

    logger.info("\nTraining completed!")
    logger.info(f"Best Micro F1: {metrics_tracker.best_metrics['micro_f1']:.4f} (epoch {metrics_tracker.best_metrics['epoch']})")


if __name__ == "__main__":
    main()
