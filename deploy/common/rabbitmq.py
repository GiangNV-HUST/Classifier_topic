"""
RabbitMQ connection and queue management.
Shared between API (publisher) and Worker (consumer).
"""

import json
import logging
import time

import pika

from deploy.common.config import DeployConfig

logger = logging.getLogger(__name__)


def get_connection(config: DeployConfig) -> pika.BlockingConnection:
    """Create a blocking connection to RabbitMQ with retry."""
    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            credentials = pika.PlainCredentials(
                config.rabbitmq_user, config.rabbitmq_password
            )
            params = pika.ConnectionParameters(
                host=config.rabbitmq_host,
                port=config.rabbitmq_port,
                virtual_host=config.rabbitmq_vhost,
                credentials=credentials,
                heartbeat=600,
                blocked_connection_timeout=300,
            )
            connection = pika.BlockingConnection(params)
            logger.info("Connected to RabbitMQ at %s:%s", config.rabbitmq_host, config.rabbitmq_port)
            return connection
        except pika.exceptions.AMQPConnectionError as e:
            if attempt == max_retries:
                logger.error("Failed to connect to RabbitMQ after %d attempts", max_retries)
                raise
            wait = 2 ** attempt
            logger.warning(
                "RabbitMQ connection attempt %d/%d failed, retrying in %ds: %s",
                attempt, max_retries, wait, e,
            )
            time.sleep(wait)


def declare_queue(channel: pika.channel.Channel, queue_name: str) -> None:
    """Declare a durable queue for task processing."""
    channel.queue_declare(queue=queue_name, durable=True)
    logger.info("Queue '%s' declared (durable)", queue_name)


def publish_message(
    channel: pika.channel.Channel,
    queue_name: str,
    message: dict,
) -> None:
    """Publish a persistent JSON message to the queue."""
    body = json.dumps(message, ensure_ascii=False)
    channel.basic_publish(
        exchange="",
        routing_key=queue_name,
        body=body.encode("utf-8"),
        properties=pika.BasicProperties(
            delivery_mode=2,  # persistent
            content_type="application/json",
        ),
    )
    logger.info("Published message to '%s': task_id=%s", queue_name, message.get("task_id"))
