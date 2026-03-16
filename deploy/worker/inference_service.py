"""
Inference Service - wraps existing model loading and prediction functions.
Loads model once at startup, reuses for all requests.
"""

import sys
import logging
import time
from pathlib import Path

import torch
import numpy as np

# Add project root to path so we can import existing code
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import TOPICS, TOPIC_SHORT_NAMES
from scripts.inference import load_model, predict_single, load_xgboost_models
from deploy.common.config import DeployConfig

logger = logging.getLogger(__name__)


class InferenceService:
    """Manages model lifecycle and runs inference."""

    def __init__(self, config: DeployConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.thresholds = 0.5  # default, overridden if thresholds file exists
        self.xgb_models = None

        self._load_model()
        self._load_thresholds()
        if config.use_xgboost_stacking:
            self._load_xgboost_models()

    def _load_model(self):
        """Load model and tokenizer once."""
        if not self.config.model_path:
            raise ValueError("MODEL_PATH is required. Set it in .env or environment.")

        logger.info("Loading model from: %s", self.config.model_path)
        start = time.time()

        self.model, self.tokenizer = load_model(
            model_path=self.config.model_path,
            tokenizer_path=None,
            use_contrastive=self.config.use_contrastive,
            device=self.config.model_device,
            use_label_aware=self.config.use_label_aware,
            use_keyword_features=self.config.use_keyword_features,
        )

        elapsed = time.time() - start
        logger.info("Model loaded in %.1fs on device=%s", elapsed, self.config.model_device)

    def _load_thresholds(self):
        """Load per-label optimized thresholds if available."""
        if not self.config.thresholds_path:
            logger.info("No thresholds file specified, using default=0.5")
            return

        thresholds_path = Path(self.config.thresholds_path)
        if not thresholds_path.exists():
            logger.warning("Thresholds file not found: %s, using default=0.5", thresholds_path)
            return

        data = torch.load(thresholds_path, map_location="cpu", weights_only=False)
        if isinstance(data, dict) and "thresholds" in data:
            self.thresholds = np.array(data["thresholds"])
        elif isinstance(data, (list, np.ndarray)):
            self.thresholds = np.array(data)
        else:
            self.thresholds = np.array(data)

        logger.info("Loaded per-label thresholds: %s", self.thresholds)

    def _load_xgboost_models(self):
        """Load XGBoost stacking models."""
        if not self.config.xgb_model_dir:
            logger.warning("XGBoost stacking enabled but XGB_MODEL_DIR not set")
            return

        logger.info("Loading XGBoost models from: %s", self.config.xgb_model_dir)
        start = time.time()
        self.xgb_models = load_xgboost_models(self.config.xgb_model_dir)
        elapsed = time.time() - start
        logger.info("Loaded %d XGBoost models in %.1fs", len(self.xgb_models), elapsed)

        # Load XGBoost-specific thresholds
        xgb_thresh_path = Path(self.config.xgb_model_dir) / "xgb_thresholds.pt"
        if xgb_thresh_path.exists():
            data = torch.load(xgb_thresh_path, map_location="cpu", weights_only=False)
            self.thresholds = np.array(data["thresholds"])
            logger.info("Loaded XGBoost thresholds: %s", self.thresholds)

    def classify(self, conversation: str) -> dict:
        """
        Classify a conversation into topics.

        Returns:
            {
                "topics": [{"index": int, "topic": str, "short_name": str, "confidence": float}],
                "predictions": [0, 1, 0, ...],
                "probabilities": [0.12, 0.89, ...],
                "num_topics": int,
            }
        """
        start = time.time()

        result = predict_single(
            model=self.model,
            tokenizer=self.tokenizer,
            conversation=conversation,
            threshold=self.thresholds,
            device=self.config.model_device,
            customer_only=self.config.customer_only,
            no_bot=self.config.no_bot,
            use_keyword_features=self.config.use_keyword_features,
            use_postprocess=self.config.use_postprocess,
            xgb_models=self.xgb_models,
        )

        # Enrich topics with short_name
        enriched_topics = []
        for t in result["topics"]:
            enriched_topics.append({
                "index": t["index"],
                "topic": t["topic"],
                "short_name": TOPIC_SHORT_NAMES[t["index"]],
                "confidence": round(t["confidence"], 4),
            })

        elapsed_ms = (time.time() - start) * 1000

        return {
            "topics": enriched_topics,
            "predictions": result["predictions"],
            "probabilities": [round(p, 4) for p in result["probabilities"]],
            "num_topics": result["num_topics"],
            "processing_time_ms": round(elapsed_ms, 1),
        }
