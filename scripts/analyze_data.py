"""
Thống kê chi tiết toàn bộ dataset VNPT Topic Classifier

Bao gồm:
1. Tổng quan dataset
2. Phân bố label (per-label count, %, imbalance ratio)
3. Số lượng label per sample
4. Label co-occurrence matrix
5. Độ dài hội thoại (words, characters, turns)
6. Phân bố speaker (KH, BOT, TVV)
7. So sánh full vs customer_only
8. Train/Val/Test split statistics
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import re
import numpy as np
import pandas as pd
from collections import Counter
from itertools import combinations

from config import TOPICS, TOPIC_SHORT_NAMES, NUM_LABELS
from src.data.dataset import (
    load_data, preprocess_chat_history, filter_customer_only,
    stratified_split_multilabel,
)


def print_header(title: str, char="="):
    width = 80
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_subheader(title: str):
    print(f"\n--- {title} ---")


# =========================================================================
# 1. TỔNG QUAN DATASET
# =========================================================================
def overview(data):
    print_header("1. TỔNG QUAN DATASET")

    labels_matrix = np.array([item["multi_hot"] for item in data])
    labels_per_sample = labels_matrix.sum(axis=1)

    print(f"  Tổng số samples         : {len(data)}")
    print(f"  Số lượng labels (topics) : {NUM_LABELS}")
    print(f"  Samples có ít nhất 1 label: {(labels_per_sample >= 1).sum()}")
    print(f"  Samples không có label   : {(labels_per_sample == 0).sum()}")

    # Data format info
    has_session = sum(1 for d in data if d.get("session_id") is not None)
    print(f"  Samples có Session ID    : {has_session}")


# =========================================================================
# 2. PHÂN BỐ LABEL
# =========================================================================
def label_distribution(data):
    print_header("2. PHÂN BỐ LABEL")

    labels_matrix = np.array([item["multi_hot"] for item in data])
    label_counts = labels_matrix.sum(axis=0).astype(int)
    total = len(data)

    # Sort by count descending
    sorted_indices = np.argsort(-label_counts)

    print(f"\n  {'#':>3}  {'ID':>3}  {'Tên viết tắt':<18}  {'Count':>6}  {'%':>7}  {'Bar'}")
    print(f"  {'─'*3}  {'─'*3}  {'─'*18}  {'─'*6}  {'─'*7}  {'─'*30}")

    max_count = label_counts.max()
    for rank, idx in enumerate(sorted_indices, 1):
        count = label_counts[idx]
        pct = count / total * 100
        bar_len = int(count / max_count * 30) if max_count > 0 else 0
        bar = "█" * bar_len
        print(f"  {rank:3d}  {idx:3d}  {TOPIC_SHORT_NAMES[idx]:<18}  {count:6d}  {pct:6.1f}%  {bar}")

    print_subheader("Imbalance Ratio")
    if label_counts.min() > 0:
        imbalance = label_counts.max() / label_counts.min()
        print(f"  Max/Min ratio: {imbalance:.1f}x")
    else:
        nonzero_min = label_counts[label_counts > 0].min() if (label_counts > 0).any() else 0
        print(f"  Max count: {label_counts.max()}, Min non-zero count: {nonzero_min}")
        if nonzero_min > 0:
            print(f"  Max/Min (non-zero) ratio: {label_counts.max() / nonzero_min:.1f}x")

    print(f"  Mean count : {label_counts.mean():.1f}")
    print(f"  Median     : {np.median(label_counts):.0f}")
    print(f"  Std        : {label_counts.std():.1f}")

    # Labels with very few samples (potential problem)
    rare_threshold = total * 0.02  # <2% of data
    rare_labels = [(idx, label_counts[idx]) for idx in range(NUM_LABELS) if label_counts[idx] < rare_threshold]
    if rare_labels:
        print_subheader(f"Rare Labels (<2% = <{rare_threshold:.0f} samples)")
        for idx, count in sorted(rare_labels, key=lambda x: x[1]):
            print(f"    [{idx:2d}] {TOPIC_SHORT_NAMES[idx]:<18}: {count} samples ({count/total*100:.1f}%)")


# =========================================================================
# 3. SỐ LƯỢNG LABEL PER SAMPLE
# =========================================================================
def labels_per_sample_dist(data):
    print_header("3. SỐ LƯỢNG LABEL PER SAMPLE")

    labels_matrix = np.array([item["multi_hot"] for item in data])
    labels_per_sample = labels_matrix.sum(axis=1).astype(int)

    counter = Counter(labels_per_sample)
    total = len(data)

    print(f"\n  {'Labels':>7}  {'Count':>6}  {'%':>7}  {'Bar'}")
    print(f"  {'─'*7}  {'─'*6}  {'─'*7}  {'─'*30}")

    max_count = max(counter.values())
    for n_labels in sorted(counter.keys()):
        count = counter[n_labels]
        pct = count / total * 100
        bar_len = int(count / max_count * 30)
        bar = "█" * bar_len
        print(f"  {n_labels:7d}  {count:6d}  {pct:6.1f}%  {bar}")

    print(f"\n  Mean  : {labels_per_sample.mean():.2f} labels/sample")
    print(f"  Median: {np.median(labels_per_sample):.0f}")
    print(f"  Min   : {labels_per_sample.min()}")
    print(f"  Max   : {labels_per_sample.max()}")
    print(f"  Std   : {labels_per_sample.std():.2f}")

    # Multi-label vs single-label
    single = (labels_per_sample == 1).sum()
    multi = (labels_per_sample > 1).sum()
    zero = (labels_per_sample == 0).sum()
    print(f"\n  Single-label samples: {single} ({single/total*100:.1f}%)")
    print(f"  Multi-label samples : {multi} ({multi/total*100:.1f}%)")
    print(f"  No-label samples    : {zero} ({zero/total*100:.1f}%)")


# =========================================================================
# 4. LABEL CO-OCCURRENCE
# =========================================================================
def label_cooccurrence(data):
    print_header("4. LABEL CO-OCCURRENCE (Top 20 cặp)")

    labels_matrix = np.array([item["multi_hot"] for item in data])

    # Co-occurrence matrix
    cooc = labels_matrix.T @ labels_matrix  # (NUM_LABELS, NUM_LABELS)
    np.fill_diagonal(cooc, 0)

    # Find top pairs
    pairs = []
    for i, j in combinations(range(NUM_LABELS), 2):
        if cooc[i, j] > 0:
            pairs.append((i, j, int(cooc[i, j])))

    pairs.sort(key=lambda x: -x[2])

    print(f"\n  {'#':>3}  {'Label A':<18}  {'Label B':<18}  {'Co-occur':>8}  {'P(B|A)':>7}  {'P(A|B)':>7}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*18}  {'─'*8}  {'─'*7}  {'─'*7}")

    label_counts = labels_matrix.sum(axis=0)
    for rank, (i, j, count) in enumerate(pairs[:20], 1):
        p_j_given_i = count / label_counts[i] * 100 if label_counts[i] > 0 else 0
        p_i_given_j = count / label_counts[j] * 100 if label_counts[j] > 0 else 0
        print(f"  {rank:3d}  {TOPIC_SHORT_NAMES[i]:<18}  {TOPIC_SHORT_NAMES[j]:<18}  {count:8d}  {p_j_given_i:6.1f}%  {p_i_given_j:6.1f}%")

    # Labels that NEVER co-occur
    never_pairs = [(i, j) for i, j in combinations(range(NUM_LABELS), 2) if cooc[i, j] == 0]
    if never_pairs and len(never_pairs) <= 30:
        print_subheader(f"Labels không bao giờ xuất hiện cùng nhau ({len(never_pairs)} cặp)")
        for i, j in never_pairs[:15]:
            print(f"    {TOPIC_SHORT_NAMES[i]:<18} - {TOPIC_SHORT_NAMES[j]:<18}")
        if len(never_pairs) > 15:
            print(f"    ... và {len(never_pairs) - 15} cặp nữa")


# =========================================================================
# 5. ĐỘ DÀI HỘI THOẠI
# =========================================================================
def conversation_length(data):
    print_header("5. ĐỘ DÀI HỘI THOẠI")

    word_counts = []
    char_counts = []
    turn_counts = []
    kh_turn_counts = []
    bot_turn_counts = []
    tvv_turn_counts = []

    for item in data:
        text = preprocess_chat_history(item["conversation"])

        words = text.split()
        word_counts.append(len(words))
        char_counts.append(len(text))

        # Count turns by speaker
        kh = len(re.findall(r'\[KH\]', text))
        bot = len(re.findall(r'\[BOT\]', text))
        tvv = len(re.findall(r'\[TVV\]', text))
        total_turns = kh + bot + tvv

        turn_counts.append(total_turns)
        kh_turn_counts.append(kh)
        bot_turn_counts.append(bot)
        tvv_turn_counts.append(tvv)

    word_counts = np.array(word_counts)
    char_counts = np.array(char_counts)
    turn_counts = np.array(turn_counts)

    def print_stats(name, arr):
        print(f"  {name:<22}: min={arr.min():>6}  max={arr.max():>6}  "
              f"mean={arr.mean():>7.0f}  median={np.median(arr):>6.0f}  std={arr.std():>6.0f}")

    print_subheader("Sau preprocessing (full conversation)")
    print_stats("Số từ (words)", word_counts)
    print_stats("Số ký tự (chars)", char_counts)
    print_stats("Số lượt nói (turns)", turn_counts)

    print_subheader("Phân bố số từ theo percentile")
    for p in [25, 50, 75, 90, 95, 99, 100]:
        print(f"    p{p:3d}: {np.percentile(word_counts, p):>6.0f} từ")

    print_subheader("Phân bố số lượt nói theo speaker")
    print_stats("  [KH]  turns", np.array(kh_turn_counts))
    print_stats("  [BOT] turns", np.array(bot_turn_counts))
    print_stats("  [TVV] turns", np.array(tvv_turn_counts))

    # Samples with very short conversations
    short = (word_counts < 20).sum()
    long_ = (word_counts > 2000).sum()
    print(f"\n  Hội thoại rất ngắn (<20 từ)  : {short} ({short/len(data)*100:.1f}%)")
    print(f"  Hội thoại rất dài  (>2000 từ): {long_} ({long_/len(data)*100:.1f}%)")


# =========================================================================
# 6. SO SÁNH FULL vs CUSTOMER_ONLY
# =========================================================================
def full_vs_customer(data):
    print_header("6. SO SÁNH FULL vs CUSTOMER_ONLY")

    full_words = []
    cust_words = []

    for item in data:
        text = preprocess_chat_history(item["conversation"])
        cust_text = filter_customer_only(text)

        full_words.append(len(text.split()))
        cust_words.append(len(cust_text.split()))

    full_words = np.array(full_words)
    cust_words = np.array(cust_words)
    ratio = cust_words / np.maximum(full_words, 1)

    print(f"  {'Metric':<25}  {'Full':>10}  {'Customer':>10}  {'Ratio':>8}")
    print(f"  {'─'*25}  {'─'*10}  {'─'*10}  {'─'*8}")
    print(f"  {'Mean words':<25}  {full_words.mean():>10.0f}  {cust_words.mean():>10.0f}  {ratio.mean():>7.1%}")
    print(f"  {'Median words':<25}  {np.median(full_words):>10.0f}  {np.median(cust_words):>10.0f}  {np.median(ratio):>7.1%}")
    print(f"  {'Min words':<25}  {full_words.min():>10}  {cust_words.min():>10}")
    print(f"  {'Max words':<25}  {full_words.max():>10}  {cust_words.max():>10}")

    # Customer-only empty
    empty = (cust_words == 0).sum()
    if empty > 0:
        print(f"\n  Customer text rỗng (0 từ): {empty} samples")


# =========================================================================
# 7. PHÂN BỐ LABEL THEO ĐỘ DÀI HỘI THOẠI
# =========================================================================
def label_by_length(data):
    print_header("7. ĐỘ DÀI HỘI THOẠI TRUNG BÌNH THEO LABEL")

    labels_matrix = np.array([item["multi_hot"] for item in data])

    word_counts = []
    for item in data:
        text = preprocess_chat_history(item["conversation"])
        word_counts.append(len(text.split()))
    word_counts = np.array(word_counts)

    print(f"\n  {'ID':>3}  {'Label':<18}  {'Count':>6}  {'Mean words':>11}  {'Median':>8}  {'Std':>8}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*6}  {'─'*11}  {'─'*8}  {'─'*8}")

    for idx in range(NUM_LABELS):
        mask = labels_matrix[:, idx] == 1
        if mask.sum() == 0:
            continue
        subset = word_counts[mask]
        print(f"  {idx:3d}  {TOPIC_SHORT_NAMES[idx]:<18}  {mask.sum():6d}  {subset.mean():11.0f}  "
              f"{np.median(subset):8.0f}  {subset.std():8.0f}")


# =========================================================================
# 8. TRAIN/VAL/TEST SPLIT
# =========================================================================
def split_statistics(data):
    print_header("8. TRAIN / VAL / TEST SPLIT")

    train_data, val_data, test_data = stratified_split_multilabel(
        data, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42
    )

    splits = {"Train": train_data, "Val": val_data, "Test": test_data}

    # Overall counts
    print(f"\n  {'Split':<8}  {'Samples':>8}  {'%':>7}")
    print(f"  {'─'*8}  {'─'*8}  {'─'*7}")
    for name, split in splits.items():
        pct = len(split) / len(data) * 100
        print(f"  {name:<8}  {len(split):8d}  {pct:6.1f}%")
    print(f"  {'Total':<8}  {len(data):8d}  100.0%")

    # Per-label distribution across splits
    print_subheader("Phân bố label theo split")
    print(f"\n  {'ID':>3}  {'Label':<18}  {'Train':>7}  {'Val':>5}  {'Test':>5}  {'Total':>6}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*7}  {'─'*5}  {'─'*5}  {'─'*6}")

    for idx in range(NUM_LABELS):
        counts = {}
        for name, split in splits.items():
            labels = np.array([item["multi_hot"] for item in split])
            counts[name] = int(labels[:, idx].sum())
        total = sum(counts.values())
        print(f"  {idx:3d}  {TOPIC_SHORT_NAMES[idx]:<18}  {counts['Train']:7d}  "
              f"{counts['Val']:5d}  {counts['Test']:5d}  {total:6d}")


# =========================================================================
# 9. POS_WEIGHT CHO BCE LOSS
# =========================================================================
def pos_weight_analysis(data):
    print_header("9. POS_WEIGHT ANALYSIS (cho BCE Loss)")

    labels_matrix = np.array([item["multi_hot"] for item in data])
    total = len(data)

    label_counts = labels_matrix.sum(axis=0)
    neg_counts = total - label_counts

    print(f"\n  {'ID':>3}  {'Label':<18}  {'Pos':>6}  {'Neg':>6}  {'Pos%':>6}  "
          f"{'Raw PW':>8}  {'Clamp[1,20]':>11}  {'sqrt(PW)':>8}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*8}  {'─'*11}  {'─'*8}")

    for idx in range(NUM_LABELS):
        pos = int(label_counts[idx])
        neg = int(neg_counts[idx])
        pos_pct = pos / total * 100
        raw_pw = neg / (pos + 1)
        clamped = np.clip(raw_pw, 1.0, 20.0)
        sqrt_pw = np.sqrt(raw_pw)
        print(f"  {idx:3d}  {TOPIC_SHORT_NAMES[idx]:<18}  {pos:6d}  {neg:6d}  {pos_pct:5.1f}%  "
              f"{raw_pw:8.1f}  {clamped:11.1f}  {sqrt_pw:8.2f}")


# =========================================================================
# 10. MẪU DỮ LIỆU
# =========================================================================
def sample_examples(data):
    print_header("10. MẪU DỮ LIỆU (3 samples đầu tiên)")

    for i, item in enumerate(data[:3]):
        text = preprocess_chat_history(item["conversation"])
        multi_hot = np.array(item["multi_hot"])
        active_labels = [TOPIC_SHORT_NAMES[j] for j in range(NUM_LABELS) if multi_hot[j] == 1]

        print(f"\n  --- Sample {i+1} ---")
        print(f"  Labels ({len(active_labels)}): {', '.join(active_labels)}")
        print(f"  Words: {len(text.split())}")

        # Truncate for display
        display_text = text[:300] + "..." if len(text) > 300 else text
        print(f"  Text: {display_text}")


# =========================================================================
# MAIN
# =========================================================================
if __name__ == "__main__":
    DATA_PATH = "data/DataClean_Combined_grouped.xlsx"

    print("Loading data...")
    data = load_data(DATA_PATH)
    print(f"Loaded {len(data)} samples")

    overview(data)
    label_distribution(data)
    labels_per_sample_dist(data)
    label_cooccurrence(data)
    conversation_length(data)
    full_vs_customer(data)
    label_by_length(data)
    split_statistics(data)
    pos_weight_analysis(data)
    sample_examples(data)

    print_header("DONE", "=")
    print("  Hoàn tất phân tích dữ liệu!")
