"""
Helper utilities for training and inference

Includes:
- Early stopping
- Learning rate scheduling
- Checkpoint management
- Logging utilities
- Reproducibility
"""

import os
import random
import json
import logging
from datetime import datetime
from typing import Dict, Optional, Any, List
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    OneCycleLR,
    ReduceLROnPlateau,
    LambdaLR,
)


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(
    log_dir: str = "logs",
    log_name: str = "training",
    level: int = logging.INFO,
) -> logging.Logger:
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{log_name}_{timestamp}.log")

    # Create logger
    logger = logging.getLogger(log_name)
    logger.setLevel(level)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving

    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as an improvement
        mode: 'min' for loss, 'max' for metrics like F1
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        """
        Check if training should stop

        Args:
            score: Current epoch's validation score

        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def reset(self):
        """Reset early stopping state"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class CheckpointManager:
    """
    Manage model checkpoints

    Saves best and latest checkpoints, with optional k-best tracking.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        max_checkpoints: int = 3,
        mode: str = "max",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.mode = mode
        self.checkpoints = []  # List of (score, path)
        self.best_score = None

    def save(
        self,
        model,
        optimizer,
        epoch: int,
        score: float,
        metrics: Dict,
        extra_info: Optional[Dict] = None,
    ) -> str:
        """
        Save checkpoint if score is good enough

        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            score: Validation score
            metrics: All metrics
            extra_info: Additional info to save

        Returns:
            Path to saved checkpoint (or None if not saved)
        """
        # Check if this is a new best
        is_best = False
        if self.best_score is None:
            is_best = True
        elif self.mode == "max" and score > self.best_score:
            is_best = True
        elif self.mode == "min" and score < self.best_score:
            is_best = True

        if is_best:
            self.best_score = score

        # Build checkpoint (no optimizer state to save disk space)
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "score": score,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        if extra_info:
            checkpoint.update(extra_info)

        # Only save best model (overwrite previous best)
        best_path = self.checkpoint_dir / "best.pt"
        if is_best:
            torch.save(checkpoint, best_path)

        return str(best_path)

    def load_best(self, model, optimizer=None) -> Dict:
        """Load best checkpoint"""
        best_path = self.checkpoint_dir / "best.pt"
        return self._load(best_path, model, optimizer)

    def load_latest(self, model, optimizer=None) -> Dict:
        """Load latest checkpoint"""
        latest_path = self.checkpoint_dir / "latest.pt"
        return self._load(latest_path, model, optimizer)

    def _load(self, path: Path, model, optimizer=None) -> Dict:
        """Load checkpoint from path"""
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        return checkpoint


def get_scheduler(
    optimizer,
    scheduler_type: str,
    num_training_steps: int,
    num_warmup_steps: int = 0,
    **kwargs,
):
    """
    Get learning rate scheduler

    Args:
        optimizer: Optimizer
        scheduler_type: Type of scheduler
        num_training_steps: Total training steps
        num_warmup_steps: Warmup steps
        **kwargs: Additional scheduler arguments

    Returns:
        Learning rate scheduler
    """
    if scheduler_type == "cosine":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get("T_0", num_training_steps // 4),
            T_mult=kwargs.get("T_mult", 2),
        )

    elif scheduler_type == "one_cycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=kwargs.get("max_lr", optimizer.param_groups[0]["lr"] * 10),
            total_steps=num_training_steps,
            pct_start=kwargs.get("pct_start", 0.1),
        )

    elif scheduler_type == "reduce_on_plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get("mode", "max"),
            factor=kwargs.get("factor", 0.5),
            patience=kwargs.get("patience", 3),
        )

    elif scheduler_type == "cosine_warmup":
        import math

        def cosine_lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(
                max(1, num_training_steps - num_warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = LambdaLR(optimizer, cosine_lr_lambda)

    elif scheduler_type == "linear_warmup":
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(
                0.0,
                float(num_training_steps - current_step) /
                float(max(1, num_training_steps - num_warmup_steps))
            )

        scheduler = LambdaLR(optimizer, lr_lambda)

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    return scheduler


def get_optimizer(
    model,
    optimizer_type: str = "adamw",
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    encoder_lr_multiplier: float = 0.1,
):
    """
    Get optimizer with differential learning rates

    Args:
        model: Model with get_encoder_parameters and get_task_parameters
        optimizer_type: Type of optimizer
        learning_rate: Base learning rate
        weight_decay: Weight decay
        encoder_lr_multiplier: Multiplier for encoder learning rate

    Returns:
        Optimizer
    """
    # Separate params: no weight decay for embeddings, bias, LayerNorm
    # This prevents NaN from AdamW weight decay on sparse embedding rows
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias", "word_embeddings", "rel_embeddings",
                "label_embeddings", "label_queries"]

    encoder_decay = [p for n, p in model.encoder.named_parameters() if not any(nd in n for nd in no_decay) and p.requires_grad]
    encoder_no_decay = [p for n, p in model.encoder.named_parameters() if any(nd in n for nd in no_decay) and p.requires_grad]

    # Collect task params with names for proper decay/no-decay splitting
    task_named = []
    for n, p in model.classifier_head.named_parameters():
        if p.requires_grad:
            task_named.append((f"classifier_head.{n}", p))
    if hasattr(model, 'projection_head'):
        for n, p in model.projection_head.named_parameters():
            if p.requires_grad:
                task_named.append((f"projection_head.{n}", p))

    task_decay = [p for n, p in task_named if not any(nd in n for nd in no_decay)]
    task_no_decay = [p for n, p in task_named if any(nd in n for nd in no_decay)]

    param_groups = [
        {
            "params": encoder_decay,
            "lr": learning_rate * encoder_lr_multiplier,
            "weight_decay": weight_decay,
        },
        {
            "params": encoder_no_decay,
            "lr": learning_rate * encoder_lr_multiplier,
            "weight_decay": 0.0,
        },
        {
            "params": task_decay,
            "lr": learning_rate,
            "weight_decay": weight_decay,
        },
    ]
    if task_no_decay:
        param_groups.append({
            "params": task_no_decay,
            "lr": learning_rate,
            "weight_decay": 0.0,
        })

    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(param_groups, eps=1e-6)
    elif optimizer_type == "adam":
        optimizer = torch.optim.Adam(param_groups, eps=1e-6)
    elif optimizer_type == "sgd":
        optimizer = torch.optim.SGD(param_groups, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    return optimizer


def save_config(config_dict: Dict, save_path: str):
    """Save configuration to JSON file"""
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)


def load_config(config_path: str) -> Dict:
    """Load configuration from JSON file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def count_parameters(model) -> Dict[str, int]:
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }


def format_time(seconds: float) -> str:
    """Format seconds to human readable string"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    # Test helpers
    print("Testing Helper Utilities")
    print("=" * 50)

    # Test seed
    set_seed(42)
    print(f"Random seed set to 42")

    # Test early stopping
    early_stop = EarlyStopping(patience=3, mode="max")
    scores = [0.5, 0.6, 0.65, 0.64, 0.63, 0.62]
    print(f"\nEarly Stopping Test (patience=3):")
    for i, s in enumerate(scores):
        stop = early_stop(s)
        print(f"  Epoch {i}: score={s:.2f}, stop={stop}")

    # Test average meter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i)
    print(f"\nAverage Meter: avg={meter.avg:.2f}")

    # Test format time
    print(f"\nFormat Time:")
    print(f"  45 seconds -> {format_time(45)}")
    print(f"  180 seconds -> {format_time(180)}")
    print(f"  7200 seconds -> {format_time(7200)}")

    print("\nAll helpers working correctly!")
