"""
LoRA Finetune Qwen2.5-7B for VNPT Topic Classification

Trains the LLM to answer 12 Yes/No questions about conversation topics.
Uses the same prompt format as judge.py for seamless integration.
Uses transformers.Trainer + peft (no trl dependency).

Usage:
    python scripts/finetune_llm.py \
        --base_model hf_models/Qwen2.5-7B-Instruct \
        --data_path data/DataClean_Combined_grouped.xlsx \
        --output_dir outputs/llm_lora \
        --epochs 3 --batch_size 2 --gradient_accumulation 8
"""

import argparse
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset as TorchDataset

sys.path.append(str(Path(__file__).parent.parent))

from config import TOPICS, NUM_LABELS
from src.llm.judge import TOPIC_QUESTIONS
from src.data.dataset import load_data, create_data_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA Finetune LLM for Topic Classification")

    # Model
    parser.add_argument("--base_model", type=str, required=True,
                       help="Base model path (e.g., hf_models/Qwen2.5-7B-Instruct)")

    # Data
    parser.add_argument("--data_path", type=str, default="data/DataClean_Combined_grouped.xlsx",
                       help="Training data (Excel or JSON)")
    parser.add_argument("--max_seq_length", type=int, default=4096,
                       help="Max sequence length for training")

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")

    # Training
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--gradient_accumulation", type=int, default=8,
                       help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")

    # Output
    parser.add_argument("--output_dir", type=str, default="outputs/llm_lora",
                       help="Output directory for LoRA adapter")
    parser.add_argument("--save_steps", type=int, default=50, help="Save checkpoint every N steps")
    parser.add_argument("--logging_steps", type=int, default=10, help="Log every N steps")

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--bf16", action="store_true", default=True, help="Use bfloat16")

    return parser.parse_args()


def build_system_prompt() -> str:
    """Same system prompt as judge.py"""
    return """Bạn là chuyên gia phân loại hội thoại dịch vụ khách hàng VNPT.

Nhiệm vụ: Phân tích cuộc hội thoại và trả lời các câu hỏi Yes/No về chủ đề.

Quy tắc:
1. Chỉ trả lời "Có" hoặc "Không" cho mỗi câu hỏi
2. Một cuộc hội thoại có thể thuộc NHIỀU chủ đề
3. Phân tích kỹ nội dung, không chỉ dựa vào từ khóa
4. Xem xét ngữ cảnh và ý định của khách hàng

Format trả lời:
Q1: [Có/Không]
Q2: [Có/Không]
...
Q14: [Có/Không]"""


def build_user_prompt(conversation: str) -> str:
    """Same user prompt as judge.py"""
    questions_text = "\n".join([
        f"Q{i+1}: {q}" for i, q in TOPIC_QUESTIONS.items()
    ])

    return f"""Cuộc hội thoại:
\"\"\"
{conversation}
\"\"\"

Trả lời các câu hỏi sau (chỉ trả lời Có hoặc Không):

{questions_text}"""


def build_assistant_response(multi_hot: List[int]) -> str:
    """Convert multi-hot labels to Q1-Q14 format"""
    lines = []
    for i in range(NUM_LABELS):
        answer = "Có" if multi_hot[i] == 1 else "Không"
        lines.append(f"Q{i+1}: {answer}")
    return "\n".join(lines)


class ChatDataset(TorchDataset):
    """Dataset that tokenizes chat-format data for causal LM training"""

    def __init__(self, data: List[Dict], tokenizer, max_seq_length: int = 4096):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.samples = []

        system_prompt = build_system_prompt()

        for sample in data:
            conversation = sample["conversation"]
            multi_hot = sample["multi_hot"]

            user_prompt = build_user_prompt(conversation)
            assistant_response = build_assistant_response(multi_hot)

            # Build full chat text using chat template
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_response},
            ]

            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            # Also build prompt-only text (without assistant response)
            # to create labels that mask the prompt
            prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            self.samples.append({
                "full_text": full_text,
                "prompt_text": prompt_text,
            })

        logger.info(f"Created {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Tokenize full text (prompt + response)
        full_encoding = self.tokenizer(
            sample["full_text"],
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            return_tensors=None,
        )

        # Tokenize prompt only (to know where response starts)
        prompt_encoding = self.tokenizer(
            sample["prompt_text"],
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = full_encoding["input_ids"]
        attention_mask = full_encoding["attention_mask"]

        # Create labels: mask prompt tokens with -100, only train on response
        labels = input_ids.copy()
        prompt_len = len(prompt_encoding["input_ids"])
        labels[:prompt_len] = [-100] * prompt_len

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class DataCollator:
    """Collator that pads to max length in batch"""

    def __init__(self, tokenizer, max_seq_length: int = 4096):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features):
        # Find max length in this batch
        max_len = min(
            max(len(f["input_ids"]) for f in features),
            self.max_seq_length,
        )

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            input_ids = f["input_ids"][:max_len]
            attention_mask = f["attention_mask"][:max_len]
            labels = f["labels"][:max_len]

            # Pad to max_len
            pad_len = max_len - len(input_ids)
            input_ids = input_ids + [self.pad_token_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len
            labels = labels + [-100] * pad_len

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("  LoRA Finetune LLM for VNPT Topic Classification")
    logger.info("=" * 60)
    logger.info(f"  Base model:   {args.base_model}")
    logger.info(f"  Data:         {args.data_path}")
    logger.info(f"  Output:       {args.output_dir}")
    logger.info(f"  LoRA r={args.lora_r}, alpha={args.lora_alpha}")
    logger.info(f"  Epochs:       {args.epochs}")
    logger.info(f"  Batch size:   {args.batch_size} x {args.gradient_accumulation} = {args.batch_size * args.gradient_accumulation}")
    logger.info(f"  LR:           {args.learning_rate}")

    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

    # Load tokenizer
    logger.info("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load and split data
    logger.info("\nLoading data...")
    train_data, val_data, test_data = create_data_splits(
        args.data_path,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=args.seed,
    )
    logger.info(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    # Prepare datasets
    logger.info("\nPreparing chat-format datasets...")
    train_dataset = ChatDataset(train_data, tokenizer, args.max_seq_length)
    val_dataset = ChatDataset(val_data, tokenizer, args.max_seq_length)

    # Print example
    logger.info("\nExample training sample (truncated):")
    example = train_dataset.samples[0]["full_text"]
    logger.info(example[:500] + "..." if len(example) > 500 else example)

    # Check token lengths
    sample_lens = []
    for s in train_dataset.samples[:100]:
        toks = tokenizer(s["full_text"], truncation=False, return_tensors=None)
        sample_lens.append(len(toks["input_ids"]))
    logger.info(f"\nToken length stats (first 100 samples):")
    logger.info(f"  Min: {min(sample_lens)}, Max: {max(sample_lens)}, Avg: {sum(sample_lens)/len(sample_lens):.0f}")
    truncated = sum(1 for l in sample_lens if l > args.max_seq_length)
    logger.info(f"  Truncated (>{args.max_seq_length}): {truncated}/{len(sample_lens)}")

    # Load model with 4-bit quantization to save VRAM
    logger.info(f"\nLoading model: {args.base_model} (4-bit quantized)")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # LoRA config
    logger.info("\nApplying LoRA...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training config
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=args.bf16,
        fp16=not args.bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )

    # Data collator
    data_collator = DataCollator(tokenizer, args.max_seq_length)

    # Trainer
    logger.info("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    logger.info("\nStarting training...")
    train_result = trainer.train()

    # Log metrics
    logger.info(f"\nTraining completed!")
    logger.info(f"  Train loss: {train_result.training_loss:.4f}")

    # Save LoRA adapter
    logger.info(f"\nSaving LoRA adapter to: {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save training config
    config_info = {
        "base_model": args.base_model,
        "data_path": args.data_path,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "train_loss": train_result.training_loss,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }
    with open(output_dir / "finetune_config.json", "w", encoding="utf-8") as f:
        json.dump(config_info, f, ensure_ascii=False, indent=2)

    logger.info("\nDone! LoRA adapter saved.")
    logger.info(f"\nTo use with ensemble:")
    logger.info(f"  python scripts/test_ensemble.py \\")
    logger.info(f"    --llm_model {args.base_model} \\")
    logger.info(f"    --lora_path {output_dir}")


if __name__ == "__main__":
    main()
