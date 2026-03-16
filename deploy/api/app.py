"""
FastAPI application entry point.
Receives chat sessions from Social Media and queues them for classification.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pika
from fastapi import FastAPI, HTTPException

from deploy.common.config import DeployConfig
from deploy.common.rabbitmq import get_connection, declare_queue, publish_message
from deploy.api.schemas import ClassifyRequest, ClassifyResponse

logger = logging.getLogger(__name__)

# Global state
config = DeployConfig.from_env()
connection: pika.BlockingConnection | None = None
channel: pika.channel.Channel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown: manage RabbitMQ connection."""
    global connection, channel
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting API service...")
    connection = get_connection(config)
    channel = connection.channel()
    declare_queue(channel, config.queue_name)
    logger.info("API ready. Listening on %s:%s", config.api_host, config.api_port)
    yield
    logger.info("Shutting down API...")
    if connection and connection.is_open:
        connection.close()


app = FastAPI(
    title="VNPT Topic Classifier API",
    description="Nhận phiên chat từ Social Media, phân loại chủ đề qua RabbitMQ worker.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/api/v1/classify", response_model=ClassifyResponse, status_code=202)
async def classify(request: ClassifyRequest):
    """
    Nhận nội dung phiên chat, đẩy vào RabbitMQ queue.
    Worker sẽ xử lý và gọi callback_url trả kết quả.
    """
    global channel, connection

    task_id = str(uuid.uuid4())

    message = {
        "task_id": task_id,
        "session_id": request.session_id,
        "conversation": request.conversation,
        "callback_url": request.callback_url,
        "metadata": request.metadata,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        # Reconnect if connection was lost
        if connection is None or connection.is_closed:
            connection = get_connection(config)
            channel = connection.channel()
            declare_queue(channel, config.queue_name)

        publish_message(channel, config.queue_name, message)
    except Exception as e:
        logger.error("Failed to publish message: %s", e)
        raise HTTPException(status_code=503, detail="Queue service unavailable") from e

    return ClassifyResponse(
        task_id=task_id,
        session_id=request.session_id,
        status="queued",
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    rabbitmq_ok = connection is not None and connection.is_open
    return {
        "status": "healthy" if rabbitmq_ok else "degraded",
        "rabbitmq": "connected" if rabbitmq_ok else "disconnected",
    }
