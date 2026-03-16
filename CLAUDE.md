# CLAUDE.md - Classifier Topic Project

## Project Overview
Vietnamese multi-label topic classifier for VNPT customer service conversations.
Classifies conversations into 14 predefined topics using PhoBERT encoder.

## Tech Stack
- **Language:** Python 3.9+
- **DL Framework:** PyTorch >= 2.0, HuggingFace Transformers >= 4.35
- **Encoder:** PhoBERT-base-v2 (768d, Vietnamese) — local at `models/phobert-base-v2/`
- **Deployment:** FastAPI + RabbitMQ + Docker
- **Data:** Pandas (Excel/JSON), scikit-learn, iterative-stratification

## Project Structure
```
config.py              # Central config (3 dataclasses: Model, Training, Inference)
src/
  data/dataset.py      # Dataset loading, preprocessing, special tokens [KH]/[BOT]/[TVV]
  models/
    classifier.py      # VNPTClassifier + VNPTClassifierWithContrastive
    losses.py           # AsymmetricFocalLoss, SupConLoss, CombinedLoss
  utils/
    helpers.py         # EarlyStopping, CheckpointManager, logging
    metrics.py         # Multi-label evaluation metrics
    keywords.py        # LABEL_KEYWORDS per label + extract_keyword_features()
    postprocess.py     # Post-processing rules for confusable label pairs
scripts/
  train.py             # Main training entry point
  inference.py         # Inference (single/batch/JSON)
  optimize_threshold.py # Per-label threshold optimization
  analyze_*.py         # Data analysis scripts
  relabel_*.py         # Data cleaning/relabeling
deploy/
  api/app.py           # FastAPI + RabbitMQ producer
  api/schemas.py       # Pydantic request/response models
  worker/
    inference_service.py # Model loading & inference
    consumer.py          # RabbitMQ consumer
    callback.py          # HTTP callback with Discord webhook support
  common/
    config.py            # DeployConfig dataclass (from env vars)
    rabbitmq.py          # Connection, queue declare, publish (shared)
  discord_bot.py       # Discord bot for testing (listens channel, calls API)
  docker-compose.yml   # Full stack (RabbitMQ + API + Worker + Discord Bot)
  Dockerfile.api       # API image (lightweight, no PyTorch)
  Dockerfile.worker    # Worker image (PyTorch + model inference)
  Dockerfile.discord   # Discord bot image (lightweight)
  .env                 # Central config for all services
  requirements.txt     # Deploy-specific deps (fastapi, pika, httpx)
data/                  # Training data (Excel/JSON)
models/                # Local pretrained models (PhoBERT, ViDeBERTa)
outputs/               # Training outputs (checkpoints, thresholds, logs)
```

## Common Commands
```bash
# Training (with keyword features)
python scripts/train.py --use_keyword_features --loss_type focal --no_bot --max_length 256
python scripts/train.py --use_contrastive --use_amp

# Inference (with post-processing rules)
python scripts/inference.py --model_path outputs/run_xxx/best.pt --use_keyword_features --use_postprocess --no_bot --input "text"

# Threshold optimization
python scripts/optimize_threshold.py

# Deploy (full stack: RabbitMQ + API + Worker + Discord Bot)
docker compose -f deploy/docker-compose.yml up -d --build

# Deploy without Discord Bot
docker compose -f deploy/docker-compose.yml up -d --build rabbitmq api worker

# Rebuild single service
docker compose -f deploy/docker-compose.yml up -d --build worker

# View logs
docker compose -f deploy/docker-compose.yml logs worker --tail 50
docker compose -f deploy/docker-compose.yml logs discord-bot --tail 20

# Test API directly (for long conversations from Excel)
python -c "
import pandas as pd, httpx
df = pd.read_excel('data/DataClean_Combined_FINAL.xlsx')
resp = httpx.post('http://localhost:8000/api/v1/classify', json={
    'session_id': 'test-0', 'conversation': df.iloc[0]['Chat History'],
    'callback_url': 'https://your-webhook-url', 'metadata': {}
}, timeout=10)
print(resp.status_code, resp.text)
"
```

## Architecture Summary
- **Encoder path:** Text → PhoBERT → [CLS] (+ keyword features) → Classification Head → Sigmoid → Post-processing → Thresholding
- **Keyword features:** 14-dim binary vector from keyword matching, concatenated to CLS embedding (768 → 782-dim). Enabled via `--use_keyword_features`
- **Post-processing:** Rule-based probability adjustment for confusable label pairs (1↔2, 3↔5, 9↔10↔13, 12↔13). Enabled via `--use_postprocess` (no retraining needed)
- **Loss:** AsymmetricFocalLoss (γ_pos=1, γ_neg=4) + optional SupConLoss (weight 0.8/0.2)

## 14 Topics (Vietnamese)
0. Tra cứu thông tin thẻ cào
1. Tra cứu thông tin sản phẩm dịch vụ chung
2. Tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao
3. Đăng ký gói cước, lắp đặt mới
4. Thay đổi thông tin khách hàng/thuê bao/gói cước
5. Gia hạn
6. Khôi phục dịch vụ
7. Cắt hủy, thanh lý dịch vụ
8. Phản ánh chất lượng phục vụ
9. Phản ánh chất lượng dịch vụ
10. Phản ánh chất lượng mạng
11. Phản ánh cước
12. Yêu cầu hỗ trợ kỹ thuật
13. Báo hỏng dịch vụ

## Conventions
- **Config-driven:** All hyperparameters in `config.py`, no magic numbers in code
- **Naming:** Classes=PascalCase, functions=snake_case, constants=UPPER_CASE
- **Type hints:** Python 3.9+ annotations throughout
- **Special tokens:** `[KH]` (customer), `[BOT]` (bot), `[TVV]` (advisor) — added to tokenizer
- **Preprocessing:** Unicode NFC normalization, mask phone/OTP/ID → `[PHONE]`/`[OTP]`/`[ID]`
- **Labels:** Multi-hot encoding `[0, 1, 0, 1, ...]`, pipe-separated in Excel
- **Checkpoints:** `.pt` files with full state_dict + metadata (config, epoch, metrics)
- **Device-agnostic:** Always use `torch.cuda.is_available()` for CUDA/CPU
- **Logging:** File + console with timestamps via `src/utils/helpers.py`

## Key Training Parameters (defaults in config.py)
- Batch size: 4 (gradient accumulation=2 → effective 8)
- Learning rate: 2e-5 (differential: encoder 0.3x, task head 1.0x)
- Max sequence length: 256 tokens
- Epochs: 15, early stopping patience: 5
- Data split: 80/10/10 (stratified multi-label)

## Deployment Architecture
```
Discord #chung ──▶ discord-bot ──HTTP──▶ api ──AMQP──▶ rabbitmq
                                                           │
                                                           ▼
Discord Webhook ◀──HTTP── worker (PhoBERT inference) ◀── rabbitmq
```

### 4 Docker Services
| Service | Image | Port | Role |
|---------|-------|------|------|
| rabbitmq | rabbitmq:3-management | 5672, 15672 | Message broker |
| api | python:3.10-slim + FastAPI | 8000 | HTTP → queue producer |
| worker | pytorch/pytorch:2.1.0 | — | ML inference consumer |
| discord-bot | python:3.10-slim + discord.py | — | Discord integration |

### Deploy Config (`deploy/.env`)
- **Must match training config:** `USE_CONTRASTIVE`, `NO_BOT`, `CUSTOMER_ONLY`, `USE_KEYWORD_FEATURES`
- **Current model:** `run_20260310_142657` (contrastive=true, no_bot=true)
- **Discord:** `DISCORD_BOT_TOKEN`, `DISCORD_CHANNEL_ID`, `DISCORD_WEBHOOK_URL`
- **API_URL:** `http://api:8000` (Docker service name, not localhost)
- **MODEL_DEVICE:** `cpu` (Docker Desktop Windows has no NVIDIA Container Toolkit)

### Async Flow
1. POST `/api/v1/classify` → returns **202 Accepted** immediately
2. Message queued in RabbitMQ (persistent, durable)
3. Worker consumes, runs inference (~300-500ms CPU)
4. Result sent to `callback_url` via HTTP POST
5. Discord webhook auto-formats as embed (detected by URL pattern)

### Known Issues / Fixes
- **PyTorch 2.10:** `torch.load()` needs `weights_only=False` for checkpoints with numpy
- **numpy 2.x:** Dockerfile.worker installs `numpy>=2.0` for checkpoint compatibility
- **pika idle timeout:** API loses RabbitMQ connection after ~5h idle → auto-reconnect on next request
- **Long Discord messages:** > 2000 chars become .txt attachments → bot reads attachments

## Important Notes
- Large model files in `models/` and `outputs/` — excluded via `.gitignore`
- Vietnamese text requires NFC normalization before tokenization
- Dataset ~9k conversations in `data/DataClean_Combined_FINAL.xlsx`
- `src/llm/`, `src/ensemble/`, `src/models/laha_attention.py` are deprecated (not imported/used)
- PhoBERT max_position_embeddings=258 → max_length must be ≤256
- Deploy env vars: `USE_KEYWORD_FEATURES`, `USE_POSTPROCESS` (set "true" to enable)
- Deploy config centralized in `deploy/.env` — all services read from this file
- Discord bot requires: Bot Token, Channel ID, Webhook URL, Message Content Intent enabled
- `callback.py` auto-detects Discord webhook URLs and formats as rich embeds
