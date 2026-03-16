"""
Deployment Configuration
Load from environment variables with sensible defaults.
"""

import os
from dataclasses import dataclass, field


@dataclass
class DeployConfig:
    """Configuration for deployment services (API + Worker)"""

    # RabbitMQ
    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_user: str = "guest"
    rabbitmq_password: str = "guest"
    rabbitmq_vhost: str = "/"
    queue_name: str = "classify_topic"

    # Model
    model_path: str = ""
    thresholds_path: str = ""
    model_device: str = "cuda"
    use_contrastive: bool = False
    use_label_aware: bool = False
    use_keyword_features: bool = False
    use_postprocess: bool = False
    use_xgboost_stacking: bool = False
    xgb_model_dir: str = ""
    customer_only: bool = False
    no_bot: bool = False

    # Callback
    callback_timeout: int = 30
    callback_max_retries: int = 3

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def rabbitmq_url(self) -> str:
        return (
            f"amqp://{self.rabbitmq_user}:{self.rabbitmq_password}"
            f"@{self.rabbitmq_host}:{self.rabbitmq_port}{self.rabbitmq_vhost}"
        )

    @classmethod
    def from_env(cls) -> "DeployConfig":
        """Load config from environment variables"""
        return cls(
            rabbitmq_host=os.getenv("RABBITMQ_HOST", "localhost"),
            rabbitmq_port=int(os.getenv("RABBITMQ_PORT", "5672")),
            rabbitmq_user=os.getenv("RABBITMQ_USER", "guest"),
            rabbitmq_password=os.getenv("RABBITMQ_PASSWORD", "guest"),
            rabbitmq_vhost=os.getenv("RABBITMQ_VHOST", "/"),
            queue_name=os.getenv("QUEUE_NAME", "classify_topic"),
            model_path=os.getenv("MODEL_PATH", ""),
            thresholds_path=os.getenv("THRESHOLDS_PATH", ""),
            model_device=os.getenv("MODEL_DEVICE", "cuda"),
            use_contrastive=os.getenv("USE_CONTRASTIVE", "false").lower() == "true",
            use_label_aware=os.getenv("USE_LABEL_AWARE", "false").lower() == "true",
            use_keyword_features=os.getenv("USE_KEYWORD_FEATURES", "false").lower() == "true",
            use_postprocess=os.getenv("USE_POSTPROCESS", "false").lower() == "true",
            use_xgboost_stacking=os.getenv("USE_XGBOOST_STACKING", "false").lower() == "true",
            xgb_model_dir=os.getenv("XGB_MODEL_DIR", ""),
            customer_only=os.getenv("CUSTOMER_ONLY", "false").lower() == "true",
            no_bot=os.getenv("NO_BOT", "false").lower() == "true",
            callback_timeout=int(os.getenv("CALLBACK_TIMEOUT", "30")),
            callback_max_retries=int(os.getenv("CALLBACK_MAX_RETRIES", "3")),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
        )
