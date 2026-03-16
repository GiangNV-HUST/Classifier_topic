"""
Phân tích phân bố độ dài token của dataset
để chọn max_length phù hợp
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from transformers import AutoTokenizer
from src.data.dataset import load_data, preprocess_chat_history, filter_customer_only, SPECIAL_TOKENS

DATA_PATH = "data/DataClean_Combined_grouped.xlsx"
ENCODER  = "vinai/phobert-base-v2"

def analyze(data, tokenizer, mode="full"):
    lengths = []
    for item in data:
        text = preprocess_chat_history(item["conversation"])
        if mode == "customer_only":
            text = filter_customer_only(text)
        ids = tokenizer.encode(text, add_special_tokens=True)
        lengths.append(len(ids))
    lengths = np.array(lengths)

    print(f"\n=== {mode.upper()} TEXT LENGTHS ===")
    print(f"  Count  : {len(lengths)}")
    print(f"  Min    : {lengths.min()}")
    print(f"  Max    : {lengths.max()}")
    print(f"  Mean   : {lengths.mean():.0f}")
    print(f"  Median : {np.median(lengths):.0f}")
    print(f"  Std    : {lengths.std():.0f}")
    print(f"\n  Coverage by max_length:")
    for max_len in [256, 512, 1024, 2048, 4096]:
        pct = (lengths <= max_len).mean() * 100
        truncated = (lengths > max_len).sum()
        print(f"    {max_len:5d}: {pct:5.1f}% covered  ({truncated} samples truncated)")

    # Percentiles
    print(f"\n  Percentiles:")
    for p in [50, 75, 90, 95, 99, 100]:
        print(f"    p{p:3d}: {np.percentile(lengths, p):.0f} tokens")

    return lengths


if __name__ == "__main__":
    import os
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    tokenizer.add_tokens(SPECIAL_TOKENS)

    print("Loading data...")
    data = load_data(DATA_PATH)
    print(f"Total samples: {len(data)}")

    full_lengths     = analyze(data, tokenizer, mode="full")
    customer_lengths = analyze(data, tokenizer, mode="customer_only")

    # Ratio
    ratio = customer_lengths / full_lengths
    print(f"\n=== CUSTOMER vs FULL ===")
    print(f"  Customer text = {ratio.mean()*100:.1f}% of full conversation (average)")
    print(f"  Range: {ratio.min()*100:.1f}% - {ratio.max()*100:.1f}%")
