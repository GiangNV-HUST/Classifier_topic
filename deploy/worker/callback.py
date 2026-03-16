"""
HTTP callback to Social Media API.
Sends classification results back after processing.
Supports Discord webhooks for testing.
"""

import logging
import time

import httpx

logger = logging.getLogger(__name__)


def _is_discord_webhook(url: str) -> bool:
    return "discord.com/api/webhooks" in url or "discordapp.com/api/webhooks" in url


def _format_discord_payload(result_data: dict) -> dict:
    """Format classification result as a Discord embed message."""
    topics = result_data.get("topics", [])
    session_id = result_data.get("session_id", "unknown")
    task_id = result_data.get("task_id", "unknown")
    processing_time = result_data.get("processing_time_ms", 0)

    # Build topic fields for embed
    topic_lines = []
    for t in topics:
        confidence_pct = t["confidence"] * 100
        bar = "█" * int(confidence_pct // 10) + "░" * (10 - int(confidence_pct // 10))
        topic_lines.append(
            f"**#{t['index']} {t['short_name']}**\n"
            f"{bar} {confidence_pct:.1f}%\n"
            f"_{t['topic']}_"
        )

    embed = {
        "title": "🏷️ Topic Classification Result",
        "color": 0x00B894,  # green
        "fields": [
            {"name": "Session ID", "value": f"`{session_id}`", "inline": True},
            {"name": "Processing Time", "value": f"`{processing_time:.1f}ms`", "inline": True},
            {"name": "Topics Found", "value": f"`{len(topics)}`", "inline": True},
        ],
        "footer": {"text": f"Task ID: {task_id}"},
    }

    if topic_lines:
        embed["fields"].append({
            "name": "── Detected Topics ──",
            "value": "\n\n".join(topic_lines),
            "inline": False,
        })

    return {"embeds": [embed]}


def send_callback(
    callback_url: str,
    result_data: dict,
    timeout: int = 30,
    max_retries: int = 3,
) -> bool:
    """
    POST classification result to the Social Media callback URL.
    Auto-detects Discord webhooks and formats accordingly.

    Uses exponential backoff on failure.
    Returns True if successful, False otherwise.
    """
    # Format payload for Discord if needed
    if _is_discord_webhook(callback_url):
        payload = _format_discord_payload(result_data)
        logger.info("Detected Discord webhook, formatting as embed")
    else:
        payload = result_data

    for attempt in range(1, max_retries + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    callback_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()

            logger.info(
                "Callback success: task_id=%s, url=%s, status=%d",
                result_data.get("task_id"),
                callback_url,
                response.status_code,
            )
            return True

        except httpx.HTTPStatusError as e:
            logger.warning(
                "Callback HTTP error (attempt %d/%d): %s %s",
                attempt, max_retries, e.response.status_code, callback_url,
            )
        except httpx.RequestError as e:
            logger.warning(
                "Callback request error (attempt %d/%d): %s %s",
                attempt, max_retries, type(e).__name__, callback_url,
            )

        if attempt < max_retries:
            wait = 2 ** attempt
            logger.info("Retrying callback in %ds...", wait)
            time.sleep(wait)

    logger.error(
        "Callback failed after %d attempts: task_id=%s, url=%s",
        max_retries,
        result_data.get("task_id"),
        callback_url,
    )
    return False
