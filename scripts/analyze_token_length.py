"""
Token Length Distribution Analysis for VNPT Topic Classifier
Analyzes full conversation, customer-only, and customer+TVV token lengths.
Uses word count * 1.3 as Vietnamese BPE approximation.
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter

# =============================================================================
# TOPICS (from config.py)
# =============================================================================
from config import TOPICS, TOPIC_SHORT_NAMES


# =============================================================================
# PREPROCESSING (from dataset.py)
# =============================================================================
def preprocess_chat_history(text):
    if not text or pd.isna(text):
        return ""
    text = str(text)
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'\[Khách_hàng\]:', '[KH]', text)
    text = re.sub(r'\[Khách\]:', '[KH]', text)
    text = re.sub(r'\[Bot\]:', '[BOT]', text)
    text = re.sub(r'\[Tư_vấn_viên\]:', '[TVV]', text)
    text = re.sub(r'\[Nhân_viên\]:', '[TVV]', text)
    text = re.sub(r'\[Nhân viên\]:', '[TVV]', text)
    text = re.sub(r'\b0[0-9]{9,10}\b', '[PHONE]', text)
    text = re.sub(r'\b[0-9]{6}\b', '[OTP]', text)
    text = re.sub(r'\b[0-9]{9}\b', '[ID]', text)
    text = re.sub(r'\b[0-9]{12}\b', '[ID]', text)
    text = re.sub(r'\*{3,}', '[MASKED]', text)
    text = re.sub(r'http[s]?://\S+', '[URL]', text)
    text = re.sub(r'www\.\S+', '[URL]', text)
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )
    text = emoji_pattern.sub('', text)
    text = text.replace('\\n', ' ')
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\r+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    return text


def filter_customer_only(text):
    segments = re.findall(r'\[KH\](.*?)(?=\[KH\]|\[BOT\]|\[TVV\]|\[OTHER\]|$)', text, re.DOTALL)
    customer_text = ' [KH]'.join(seg.strip() for seg in segments if seg.strip())
    if customer_text:
        return '[KH] ' + customer_text
    return text


def filter_customer_and_tvv(text):
    """Keep only [KH] and [TVV] messages, remove [BOT]."""
    segments = re.findall(r'(\[KH\]|\[TVV\])(.*?)(?=\[KH\]|\[BOT\]|\[TVV\]|\[OTHER\]|$)', text, re.DOTALL)
    parts = []
    for speaker, content in segments:
        content = content.strip()
        if content:
            parts.append(f"{speaker} {content}")
    if parts:
        return ' '.join(parts)
    return text


def labels_to_multi_hot(labels_str):
    multi_hot = np.zeros(len(TOPICS), dtype=np.float32)
    if pd.isna(labels_str) or not labels_str:
        return multi_hot
    labels = [l.strip() for l in str(labels_str).split('|')]
    for label in labels:
        label = label.strip()
        if label in TOPICS:
            multi_hot[TOPICS.index(label)] = 1.0
    return multi_hot


def approx_token_count(text):
    """Approximate BPE token count: word_count * 1.3 for Vietnamese."""
    if not text:
        return 0
    words = text.split()
    return int(len(words) * 1.3)


def print_distribution(name, counts):
    """Print distribution statistics."""
    counts = np.array(counts)
    n = len(counts)
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"  ({n} samples)")
    print(f"{'='*70}")
    print(f"  Min    : {np.min(counts):>8.0f}")
    print(f"  P10    : {np.percentile(counts, 10):>8.0f}")
    print(f"  P25    : {np.percentile(counts, 25):>8.0f}")
    print(f"  Median : {np.percentile(counts, 50):>8.0f}")
    print(f"  P75    : {np.percentile(counts, 75):>8.0f}")
    print(f"  P90    : {np.percentile(counts, 90):>8.0f}")
    print(f"  P95    : {np.percentile(counts, 95):>8.0f}")
    print(f"  Max    : {np.max(counts):>8.0f}")
    print(f"  Mean   : {np.mean(counts):>8.1f}")
    print(f"  Std    : {np.std(counts):>8.1f}")

    print(f"\n  Coverage at different max_length thresholds:")
    print(f"  {'max_length':>12} | {'Fits':>8} | {'% Fits':>8} | {'% Truncated':>12}")
    print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*8}-+-{'-'*12}")
    for max_len in [256, 512, 768, 1024]:
        fits = np.sum(counts <= max_len)
        pct_fits = 100.0 * fits / n
        pct_truncated = 100.0 - pct_fits
        print(f"  {max_len:>12} | {fits:>8} | {pct_fits:>7.1f}% | {pct_truncated:>10.1f}%")

    # Also show how much content is lost on average when truncated
    print(f"\n  Average % of tokens KEPT at each max_length:")
    for max_len in [256, 512, 768, 1024]:
        kept = np.minimum(counts, max_len)
        avg_pct_kept = 100.0 * np.mean(kept / np.maximum(counts, 1))
        print(f"    max_length={max_len:>5}: {avg_pct_kept:>6.1f}% of content kept on average")


def main():
    data_path = r"c:\Users\GIANG\OneDrive - Hanoi University of Science and Technology\Documents\VNPT_Media_Software\Classifier_topic\data\DataClean_Combined_grouped.xlsx"

    print("Loading data...")
    df = pd.read_excel(data_path)
    print(f"Total rows in Excel: {len(df)}")

    # Detect columns
    chat_col = 'Chat History' if 'Chat History' in df.columns else 'conversation'
    label_col = 'Labels (gop)' if 'Labels (gop)' in df.columns else 'Labels' if 'Labels' in df.columns else 'Label'
    print(f"Using columns: chat='{chat_col}', label='{label_col}'")
    print(f"All columns: {list(df.columns)}")

    # Filter to valid samples (same logic as load_data in dataset.py)
    valid_conversations = []
    removed_no_label = 0
    removed_has_excluded = 0

    for _, row in df.iterrows():
        conversation = row[chat_col] if pd.notna(row[chat_col]) else ""
        multi_hot = labels_to_multi_hot(row[label_col])

        if sum(multi_hot) == 0:
            removed_no_label += 1
            continue

        raw_labels = [l.strip() for l in str(row[label_col]).split('|')] if pd.notna(row[label_col]) else []
        has_excluded_label = False
        for label in raw_labels:
            if not label:
                continue
            matched = label in TOPICS
            if not matched:
                has_excluded_label = True
                break

        if has_excluded_label:
            removed_has_excluded += 1
            continue

        valid_conversations.append(conversation)

    print(f"\nFiltering results:")
    print(f"  Removed (no valid label): {removed_no_label}")
    print(f"  Removed (has excluded label): {removed_has_excluded}")
    print(f"  Valid samples: {len(valid_conversations)}")

    # Preprocess all conversations
    print("\nPreprocessing conversations...")
    preprocessed = [preprocess_chat_history(conv) for conv in valid_conversations]

    # Compute token counts for 3 modes
    full_tokens = []
    customer_only_tokens = []
    customer_tvv_tokens = []

    for text in preprocessed:
        # Mode 1: Full conversation
        full_tokens.append(approx_token_count(text))

        # Mode 2: Customer only
        cust_text = filter_customer_only(text)
        customer_only_tokens.append(approx_token_count(cust_text))

        # Mode 3: Customer + TVV (no bot)
        cust_tvv_text = filter_customer_and_tvv(text)
        customer_tvv_tokens.append(approx_token_count(cust_tvv_text))

    # Print distributions
    print_distribution("MODE 1: FULL CONVERSATION (all speakers)", full_tokens)
    print_distribution("MODE 2: CUSTOMER ONLY ([KH] messages)", customer_only_tokens)
    print_distribution("MODE 3: CUSTOMER + TVV (no bot)", customer_tvv_tokens)

    # =============================================================================
    # BOT GREETING ANALYSIS
    # =============================================================================
    print(f"\n{'='*70}")
    print(f"  BOT GREETING ANALYSIS")
    print(f"{'='*70}")

    # Find the bot greeting pattern at the start of conversations
    bot_greeting_pattern = re.compile(r'^\[BOT\]\s*(.*?)(?=\[KH\]|\[TVV\]|\[BOT\]|$)', re.DOTALL)

    greeting_texts = []
    greeting_token_counts = []
    conversations_with_bot_start = 0

    for text in preprocessed:
        if text.startswith('[BOT]'):
            conversations_with_bot_start += 1
            m = bot_greeting_pattern.match(text)
            if m:
                greeting = m.group(1).strip()
                greeting_texts.append(greeting)
                greeting_token_counts.append(approx_token_count(greeting))

    print(f"\n  Conversations starting with [BOT]: {conversations_with_bot_start} / {len(preprocessed)} "
          f"({100*conversations_with_bot_start/len(preprocessed):.1f}%)")

    if greeting_texts:
        greeting_token_counts = np.array(greeting_token_counts)
        print(f"  Bot greeting token stats:")
        print(f"    Min   : {np.min(greeting_token_counts)}")
        print(f"    Median: {np.median(greeting_token_counts):.0f}")
        print(f"    Mean  : {np.mean(greeting_token_counts):.1f}")
        print(f"    Max   : {np.max(greeting_token_counts)}")

        # Show most common greeting patterns (first 80 chars)
        greeting_prefixes = [g[:100] for g in greeting_texts]
        counter = Counter(greeting_prefixes)
        print(f"\n  Top 5 most common bot greeting patterns (first 100 chars):")
        for pattern, count in counter.most_common(5):
            pct = 100.0 * count / len(greeting_texts)
            tok = approx_token_count(pattern)
            print(f"    [{count:>5} times, {pct:>5.1f}%, ~{tok} tokens] \"{pattern}...\"")

        # What % of full conversation is bot greeting?
        full_arr = np.array(full_tokens)
        greeting_pct = 100.0 * greeting_token_counts / np.maximum(full_arr[:len(greeting_token_counts)], 1)
        # Only for conversations that start with bot
        bot_start_full = full_arr[:conversations_with_bot_start]

        print(f"\n  Bot greeting as % of full conversation (for conversations starting with [BOT]):")
        print(f"    Mean  : {np.mean(greeting_pct):.1f}%")
        print(f"    Median: {np.median(greeting_pct):.1f}%")
        print(f"    Max   : {np.max(greeting_pct):.1f}%")

    # =============================================================================
    # COMPARISON: token savings from filtering
    # =============================================================================
    print(f"\n{'='*70}")
    print(f"  TOKEN SAVINGS COMPARISON")
    print(f"{'='*70}")
    full_arr = np.array(full_tokens)
    cust_arr = np.array(customer_only_tokens)
    cust_tvv_arr = np.array(customer_tvv_tokens)

    print(f"\n  Average token counts:")
    print(f"    Full conversation  : {np.mean(full_arr):>8.1f}")
    print(f"    Customer + TVV     : {np.mean(cust_tvv_arr):>8.1f}  (saves {100*(1 - np.mean(cust_tvv_arr)/np.mean(full_arr)):.1f}%)")
    print(f"    Customer only      : {np.mean(cust_arr):>8.1f}  (saves {100*(1 - np.mean(cust_arr)/np.mean(full_arr)):.1f}%)")

    print(f"\n  Median token counts:")
    print(f"    Full conversation  : {np.median(full_arr):>8.0f}")
    print(f"    Customer + TVV     : {np.median(cust_tvv_arr):>8.0f}")
    print(f"    Customer only      : {np.median(cust_arr):>8.0f}")

    # Key recommendation
    print(f"\n{'='*70}")
    print(f"  RECOMMENDATION")
    print(f"{'='*70}")
    for mode_name, arr in [("Full", full_arr), ("Customer+TVV", cust_tvv_arr), ("Customer only", cust_arr)]:
        fits_256 = 100 * np.sum(arr <= 256) / len(arr)
        fits_512 = 100 * np.sum(arr <= 512) / len(arr)
        print(f"  {mode_name:>15}: {fits_256:>5.1f}% fit in 256 tokens, {fits_512:>5.1f}% fit in 512 tokens")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
