"""
Discord Bot for testing Topic Classification.
Listens for messages in a designated channel, sends them to the classify API,
and results are returned via Discord webhook embed.

Usage:
    1. Set environment variables (or create deploy/.env.discord)
    2. pip install discord.py httpx python-dotenv
    3. python deploy/discord_bot.py

Required env vars:
    DISCORD_BOT_TOKEN   - Bot token from Discord Developer Portal
    DISCORD_CHANNEL_ID  - Channel ID to listen in
    DISCORD_WEBHOOK_URL - Webhook URL of that channel
    API_URL             - Classify API URL (default: http://localhost:8000)
"""

import os
import logging
import asyncio

import discord
import httpx
from dotenv import load_dotenv

# Load env from deploy/.env.discord if exists, fallback to deploy/.env
load_dotenv(os.path.join(os.path.dirname(__file__), ".env.discord"))
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Config
BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "")
CHANNEL_ID = int(os.getenv("DISCORD_CHANNEL_ID", "0"))
WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
API_URL = os.getenv("API_URL", "http://localhost:8000")

if not BOT_TOKEN:
    raise ValueError("DISCORD_BOT_TOKEN is required")
if not CHANNEL_ID:
    raise ValueError("DISCORD_CHANNEL_ID is required")
if not WEBHOOK_URL:
    raise ValueError("DISCORD_WEBHOOK_URL is required")

# Discord client setup
intents = discord.Intents.default()
intents.message_content = True  # Required to read message content
client = discord.Client(intents=intents)

# Counter for session IDs
message_counter = 0


@client.event
async def on_ready():
    logger.info("Bot logged in as %s (ID: %s)", client.user.name, client.user.id)
    logger.info("Listening on channel ID: %s", CHANNEL_ID)
    logger.info("API URL: %s", API_URL)


@client.event
async def on_message(message: discord.Message):
    global message_counter

    # Ignore bot's own messages and other bots
    if message.author.bot:
        return

    # Only listen in the designated channel
    if message.channel.id != CHANNEL_ID:
        return

    # Get conversation text from message content or attached .txt file
    conversation = message.content.strip()

    # Discord converts long messages to .txt attachments
    if not conversation and message.attachments:
        for att in message.attachments:
            if att.filename.endswith(".txt"):
                try:
                    file_bytes = await att.read()
                    conversation = file_bytes.decode("utf-8").strip()
                    logger.info("Read conversation from attachment: %s (%d chars)", att.filename, len(conversation))
                    break
                except Exception as e:
                    logger.error("Failed to read attachment: %s", e)

    if not conversation:
        return

    message_counter += 1
    session_id = f"discord-{message_counter}"

    logger.info(
        "Received message from %s (session=%s, length=%d chars)",
        message.author.name, session_id, len(conversation),
    )

    # React to indicate processing
    try:
        await message.add_reaction("\u23f3")  # hourglass
    except discord.errors.Forbidden:
        pass

    # Send to classify API
    try:
        payload = {
            "session_id": session_id,
            "conversation": conversation,
            "callback_url": WEBHOOK_URL,
            "metadata": {
                "discord_user": message.author.name,
                "discord_message_id": str(message.id),
            },
        }

        async with httpx.AsyncClient(timeout=10) as http_client:
            resp = await http_client.post(
                f"{API_URL}/api/v1/classify",
                json=payload,
            )

        if resp.status_code == 202:
            data = resp.json()
            logger.info("Queued: task_id=%s", data.get("task_id"))
            # Remove hourglass, add checkmark
            try:
                await message.remove_reaction("\u23f3", client.user)
                await message.add_reaction("\u2705")  # checkmark
            except discord.errors.Forbidden:
                pass
        else:
            logger.error("API error: %s %s", resp.status_code, resp.text)
            try:
                await message.remove_reaction("\u23f3", client.user)
                await message.add_reaction("\u274c")  # cross mark
            except discord.errors.Forbidden:
                pass
            await message.reply(
                f"API error: {resp.status_code}",
                mention_author=False,
            )

    except httpx.RequestError as e:
        logger.error("Request failed: %s", e)
        try:
            await message.remove_reaction("\u23f3", client.user)
            await message.add_reaction("\u274c")
        except discord.errors.Forbidden:
            pass
        await message.reply(
            "Cannot connect to API. Is the Docker stack running?",
            mention_author=False,
        )


def main():
    logger.info("Starting Discord bot...")
    client.run(BOT_TOKEN)


if __name__ == "__main__":
    main()
