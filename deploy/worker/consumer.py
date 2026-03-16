"""
RabbitMQ Consumer Worker.
Consumes classification tasks from queue, runs inference, sends callback.

Run as: python -m deploy.worker.consumer
"""

import json
import logging
import signal
import sys
import time
from pathlib import Path

import pika

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deploy.common.config import DeployConfig
from deploy.common.rabbitmq import get_connection, declare_queue
from deploy.worker.inference_service import InferenceService
from deploy.worker.callback import send_callback

logger = logging.getLogger(__name__)

# Max redelivery attempts before discarding a message
MAX_REDELIVERIES = 3


class Worker:
    """Consumes messages from RabbitMQ and processes them."""

    def __init__(self, config: DeployConfig):
        self.config = config
        self.connection = None
        self.channel = None
        self.should_stop = False

        # Load model once
        logger.info("Initializing inference service...")
        self.inference = InferenceService(config)
        logger.info("Inference service ready.")

    def start(self):
        """Connect to RabbitMQ and start consuming."""
        self._connect()

        # Graceful shutdown on SIGINT/SIGTERM
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info("Worker started. Waiting for messages on queue '%s'...", self.config.queue_name)

        while not self.should_stop:
            try:
                self.channel.basic_qos(prefetch_count=1)
                self.channel.basic_consume(
                    queue=self.config.queue_name,
                    on_message_callback=self._on_message,
                    auto_ack=False,
                )
                self.channel.start_consuming()
            except pika.exceptions.ConnectionClosedByBroker:
                logger.warning("Connection closed by broker, reconnecting...")
                self._connect()
            except pika.exceptions.AMQPChannelError as e:
                logger.error("Channel error: %s, reconnecting...", e)
                self._connect()
            except pika.exceptions.AMQPConnectionError:
                logger.warning("Connection lost, reconnecting in 5s...")
                time.sleep(5)
                self._connect()

        logger.info("Worker stopped.")

    def _connect(self):
        """Establish RabbitMQ connection and channel."""
        self.connection = get_connection(self.config)
        self.channel = self.connection.channel()
        declare_queue(self.channel, self.config.queue_name)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info("Received signal %s, shutting down...", signum)
        self.should_stop = True
        if self.channel and self.channel.is_open:
            self.channel.stop_consuming()

    def _on_message(self, channel, method, properties, body):
        """Process a single message from the queue."""
        task_id = "unknown"
        try:
            message = json.loads(body.decode("utf-8"))
            task_id = message.get("task_id", "unknown")
            session_id = message.get("session_id", "")
            conversation = message.get("conversation", "")
            callback_url = message.get("callback_url", "")

            logger.info("Processing task_id=%s, session_id=%s", task_id, session_id)

            # Run inference
            result = self.inference.classify(conversation)

            # Log full result for debugging
            logger.info(
                "Result task_id=%s: topics=%s, probabilities=%s",
                task_id,
                json.dumps(result["topics"], ensure_ascii=False),
                result["probabilities"],
            )

            # Build callback payload
            callback_data = {
                "task_id": task_id,
                "session_id": session_id,
                "status": "success",
                "topics": result["topics"],
                "processing_time_ms": result["processing_time_ms"],
            }

            # Send callback
            success = send_callback(
                callback_url=callback_url,
                result_data=callback_data,
                timeout=self.config.callback_timeout,
                max_retries=self.config.callback_max_retries,
            )

            if success:
                channel.basic_ack(delivery_tag=method.delivery_tag)
                logger.info(
                    "Task completed: task_id=%s, topics=%d, time=%.1fms",
                    task_id, result["num_topics"], result["processing_time_ms"],
                )
            else:
                # Callback failed - still ack the message (inference was successful)
                # Log for manual retry if needed
                channel.basic_ack(delivery_tag=method.delivery_tag)
                logger.error(
                    "Callback failed but inference succeeded: task_id=%s, callback_url=%s",
                    task_id, callback_url,
                )

        except json.JSONDecodeError:
            logger.error("Invalid JSON in message, discarding: %s", body[:200])
            channel.basic_ack(delivery_tag=method.delivery_tag)

        except Exception as e:
            logger.error("Error processing task_id=%s: %s", task_id, e, exc_info=True)
            # Requeue if not redelivered too many times
            if method.redelivered:
                logger.error("Message already redelivered, discarding: task_id=%s", task_id)
                channel.basic_ack(delivery_tag=method.delivery_tag)
            else:
                logger.info("Requeuing message: task_id=%s", task_id)
                channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = DeployConfig.from_env()
    worker = Worker(config)
    worker.start()


if __name__ == "__main__":
    main()
