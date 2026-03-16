"""
Annotation Quality Analysis for VNPT Topic Classifier Dataset

Analyzes label ambiguity and inconsistency across confusable label pairs.
Checks keyword-based heuristics to detect potential mislabeling.
"""

import sys
import io
import re
import unicodedata
import random
from collections import defaultdict

# UTF-8 output for Vietnamese
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
import pandas as pd

random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

TOPICS = [
    "Khách hàng tra cứu thông tin thẻ cào",                                                    # 0
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",                                     # 1
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",                    # 2
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",                                     # 3
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước", # 4
    "Khách hàng có nhu cầu gia hạn",                                                            # 5
    "Khách hàng có nhu cầu khôi phục dịch vụ",                                                  # 6
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",                                         # 7
    "Khách hàng phản ánh về chất lượng phục vụ",                                                # 8
    "Khách hàng phản ánh về chất lượng dịch vụ",                                                # 9
    "Khách hàng phản ánh về chất lượng mạng",                                                   # 10
    "Khách hàng phản ánh về cước",                                                              # 11
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",                                                      # 12
    "Khách hàng báo hỏng dịch vụ",                                                              # 13
]

SHORT_NAMES = [
    "Thẻ cào", "SPDV chung", "SPDV thuê bao", "Đăng ký mới", "Thay đổi TT",
    "Gia hạn", "Khôi phục", "Cắt hủy", "CL phục vụ", "CL dịch vụ",
    "CL mạng", "Cước", "Hỗ trợ KT", "Báo hỏng"
]

# Confusable pairs to analyze
CONFUSABLE_PAIRS = [
    (1, 2, "SPDV chung vs SPDV thuê bao"),
    (3, 5, "Đăng ký mới vs Gia hạn"),
    (9, 13, "CL dịch vụ vs Báo hỏng"),
    (9, 12, "CL dịch vụ vs Hỗ trợ KT"),
]

# Additional pairs worth checking
EXTRA_PAIRS = [
    (4, 3, "Thay đổi TT vs Đăng ký mới"),
    (4, 5, "Thay đổi TT vs Gia hạn"),
    (10, 13, "CL mạng vs Báo hỏng"),
    (10, 12, "CL mạng vs Hỗ trợ KT"),
    (8, 9, "CL phục vụ vs CL dịch vụ"),
]


def labels_to_multi_hot(labels_str, topic_list):
    """Convert pipe-separated labels to multi-hot vector."""
    multi_hot = np.zeros(len(topic_list), dtype=np.float32)
    if pd.isna(labels_str) or not labels_str:
        return multi_hot
    labels = [l.strip() for l in str(labels_str).split('|')]
    for label in labels:
        label = label.strip()
        if label in topic_list:
            multi_hot[topic_list.index(label)] = 1.0
    return multi_hot


def normalize_text(text):
    """Normalize Vietnamese text for keyword matching."""
    if pd.isna(text) or not text:
        return ""
    text = unicodedata.normalize('NFC', str(text).lower())
    return text


# ============================================================================
# LOAD DATA
# ============================================================================
print("=" * 80)
print("ANNOTATION QUALITY ANALYSIS - VNPT Topic Classifier Dataset")
print("=" * 80)

data_path = "data/DataClean_Combined_FINAL.xlsx"
df = pd.read_excel(data_path)
print(f"\nDataset: {data_path}")
print(f"Total rows: {len(df)}")
print(f"Columns: {list(df.columns)}")

# Convert labels to multi-hot
multi_hots = []
valid_mask = []
for _, row in df.iterrows():
    mh = labels_to_multi_hot(row['Labels'], TOPICS)
    multi_hots.append(mh)
    valid_mask.append(mh.sum() > 0)

df['multi_hot'] = multi_hots
df['valid'] = valid_mask
df['text_lower'] = df['Chat History'].apply(normalize_text)

n_valid = df['valid'].sum()
n_invalid = (~df['valid']).sum()
print(f"Valid (at least 1 of 14 labels): {n_valid}")
print(f"Invalid (labels outside 14 topics): {n_invalid}")

# Work only with valid rows
df_valid = df[df['valid']].copy().reset_index(drop=True)

# ============================================================================
# 1. LABEL DISTRIBUTION
# ============================================================================
print("\n" + "=" * 80)
print("1. LABEL DISTRIBUTION")
print("=" * 80)

label_counts = np.stack(df_valid['multi_hot'].values).sum(axis=0)
for i in range(14):
    print(f"  L{i:2d} ({SHORT_NAMES[i]:15s}): {int(label_counts[i]):5d} samples")

labels_per_sample = np.stack(df_valid['multi_hot'].values).sum(axis=1)
print(f"\nLabels per sample: mean={labels_per_sample.mean():.2f}, "
      f"min={int(labels_per_sample.min())}, max={int(labels_per_sample.max())}")
for n in range(1, int(labels_per_sample.max()) + 1):
    cnt = (labels_per_sample == n).sum()
    if cnt > 0:
        print(f"  {n} labels: {cnt} samples ({cnt/len(df_valid)*100:.1f}%)")

# ============================================================================
# 2. CO-OCCURRENCE MATRIX
# ============================================================================
print("\n" + "=" * 80)
print("2. LABEL CO-OCCURRENCE MATRIX (pairs with overlap > 0)")
print("=" * 80)

mh_matrix = np.stack(df_valid['multi_hot'].values)
cooccurrence = np.zeros((14, 14), dtype=int)
for i in range(14):
    for j in range(i + 1, 14):
        overlap = ((mh_matrix[:, i] == 1) & (mh_matrix[:, j] == 1)).sum()
        cooccurrence[i][j] = overlap
        cooccurrence[j][i] = overlap

print(f"\n{'':>15s}", end="")
for j in range(14):
    print(f" L{j:02d}", end="")
print()
for i in range(14):
    print(f"  L{i:02d} {SHORT_NAMES[i]:10s}", end="")
    for j in range(14):
        if i == j:
            print(f"   -", end="")
        elif cooccurrence[i][j] > 0:
            print(f" {cooccurrence[i][j]:3d}", end="")
        else:
            print(f"   .", end="")
    print()

# Top co-occurring pairs
print("\nTop 15 co-occurring pairs:")
pairs = []
for i in range(14):
    for j in range(i + 1, 14):
        if cooccurrence[i][j] > 0:
            pairs.append((cooccurrence[i][j], i, j))
pairs.sort(reverse=True)
for count, i, j in pairs[:15]:
    jaccard = count / (label_counts[i] + label_counts[j] - count)
    print(f"  L{i}({SHORT_NAMES[i]}) + L{j}({SHORT_NAMES[j]}): "
          f"{count} overlaps (Jaccard={jaccard:.3f})")

# ============================================================================
# 3. CONFUSABLE PAIR ANALYSIS (with conversation samples)
# ============================================================================
print("\n" + "=" * 80)
print("3. CONFUSABLE PAIR ANALYSIS (with conversation samples)")
print("=" * 80)

for la, lb, pair_name in CONFUSABLE_PAIRS:
    has_a = mh_matrix[:, la] == 1
    has_b = mh_matrix[:, lb] == 1
    both = has_a & has_b
    only_a = has_a & ~has_b
    only_b = ~has_a & has_b

    n_both = both.sum()
    n_only_a = only_a.sum()
    n_only_b = only_b.sum()

    print(f"\n--- {pair_name} (L{la} vs L{lb}) ---")
    print(f"  Both labels:   {n_both}")
    print(f"  Only L{la} ({SHORT_NAMES[la]}): {n_only_a}")
    print(f"  Only L{lb} ({SHORT_NAMES[lb]}): {n_only_b}")
    print(f"  Overlap rate:  {n_both / (n_both + n_only_a + n_only_b) * 100:.1f}%")

    # Sample BOTH-label conversations
    both_indices = np.where(both)[0]
    if len(both_indices) > 0:
        sample_indices = random.sample(list(both_indices), min(5, len(both_indices)))
        print(f"\n  [BOTH L{la}+L{lb}] Sample conversations:")
        for idx in sample_indices:
            row = df_valid.iloc[idx]
            text = str(row['Chat History'])[:200]
            active = [SHORT_NAMES[k] for k in range(14) if row['multi_hot'][k] == 1]
            print(f"    Row {idx} | Labels: {', '.join(active)}")
            print(f"    Text: {text}...")
            print()

    # Sample ONLY-A conversations
    only_a_indices = np.where(only_a)[0]
    if len(only_a_indices) > 0:
        sample_indices = random.sample(list(only_a_indices), min(3, len(only_a_indices)))
        print(f"  [ONLY L{la} ({SHORT_NAMES[la]})] Sample conversations:")
        for idx in sample_indices:
            row = df_valid.iloc[idx]
            text = str(row['Chat History'])[:200]
            active = [SHORT_NAMES[k] for k in range(14) if row['multi_hot'][k] == 1]
            print(f"    Row {idx} | Labels: {', '.join(active)}")
            print(f"    Text: {text}...")
            print()

    # Sample ONLY-B conversations
    only_b_indices = np.where(only_b)[0]
    if len(only_b_indices) > 0:
        sample_indices = random.sample(list(only_b_indices), min(3, len(only_b_indices)))
        print(f"  [ONLY L{lb} ({SHORT_NAMES[lb]})] Sample conversations:")
        for idx in sample_indices:
            row = df_valid.iloc[idx]
            text = str(row['Chat History'])[:200]
            active = [SHORT_NAMES[k] for k in range(14) if row['multi_hot'][k] == 1]
            print(f"    Row {idx} | Labels: {', '.join(active)}")
            print(f"    Text: {text}...")
            print()

# ============================================================================
# 4. KEYWORD-BASED SUSPICIOUS PATTERN DETECTION
# ============================================================================
print("\n" + "=" * 80)
print("4. KEYWORD-BASED SUSPICIOUS PATTERN DETECTION")
print("=" * 80)

# Define keyword patterns for each check
checks = {
    "L1_without_L2_has_personal_ref": {
        "desc": "Has 'của tôi/số tôi/thuê bao tôi/sim tôi' but labeled L1 (SPDV chung) WITHOUT L2 (SPDV thuê bao)",
        "condition": lambda mh: mh[1] == 1 and mh[2] == 0,
        "keywords": [r'của tôi', r'số tôi', r'thuê bao tôi', r'sim tôi', r'số của tôi',
                     r'thuê bao của tôi', r'sim của tôi', r'gói của tôi', r'gói cước của tôi',
                     r'của em', r'số em', r'tài khoản của tôi', r'tài khoản tôi'],
    },
    "L3_without_L5_has_renewal": {
        "desc": "Has 'gia hạn/hết hạn/đã hết/hết ngày/renew' but labeled L3 (Đăng ký mới) WITHOUT L5 (Gia hạn)",
        "condition": lambda mh: mh[3] == 1 and mh[5] == 0,
        "keywords": [r'gia hạn', r'hết hạn', r'đã hết', r'hết ngày', r'hết gói',
                     r'hết data', r'hết dung lượng', r'gia hạn gói'],
    },
    "L5_without_L3_has_new_signup": {
        "desc": "Has 'đăng ký mới/lắp đặt mới/lắp mới/mở mới' but labeled L5 (Gia hạn) WITHOUT L3 (Đăng ký mới)",
        "condition": lambda mh: mh[5] == 1 and mh[3] == 0,
        "keywords": [r'đăng ký mới', r'lắp đặt mới', r'lắp mới', r'mở mới',
                     r'đăng ký lần đầu', r'chưa có gói'],
    },
    "L9_without_L13_has_total_loss": {
        "desc": "Has 'mất hoàn toàn/không hoạt động/modem hỏng/mất tín hiệu/mất mạng hoàn toàn' but labeled L9 (CL dịch vụ) WITHOUT L13 (Báo hỏng)",
        "condition": lambda mh: mh[9] == 1 and mh[13] == 0,
        "keywords": [r'mất hoàn toàn', r'không hoạt động', r'modem hỏng', r'hỏng modem',
                     r'mất tín hiệu', r'mất mạng hoàn toàn', r'không dùng được',
                     r'không sử dụng được', r'mất kết nối', r'không có mạng',
                     r'không vào được mạng', r'không kết nối được'],
    },
    "L13_without_L9_has_quality_issue": {
        "desc": "Has 'chậm/lag/yếu/không ổn định' but labeled L13 (Báo hỏng) WITHOUT L9 (CL dịch vụ)",
        "condition": lambda mh: mh[13] == 1 and mh[9] == 0,
        "keywords": [r'mạng chậm', r'mạng yếu', r'wifi chậm', r'internet chậm',
                     r'không ổn định', r'hay bị ngắt', r'chập chờn', r'lag'],
    },
    "L2_without_L1_general_query": {
        "desc": "Has generic product query keywords but labeled L2 (SPDV thuê bao) WITHOUT L1 (SPDV chung) - possible over-specificity",
        "condition": lambda mh: mh[2] == 1 and mh[1] == 0,
        "keywords": [r'cho hỏi.*gói nào', r'có gói nào', r'gói cước nào',
                     r'thông tin.*gói', r'giá.*gói', r'gói.*giá bao nhiêu'],
    },
}

suspicious_counts = {}

for check_name, check_info in checks.items():
    print(f"\n--- {check_info['desc']} ---")
    count = 0
    examples = []

    for idx, row in df_valid.iterrows():
        mh = row['multi_hot']
        if not check_info['condition'](mh):
            continue

        text_lower = row['text_lower']
        matched_keywords = []
        for kw in check_info['keywords']:
            if re.search(kw, text_lower):
                matched_keywords.append(kw)

        if matched_keywords:
            count += 1
            if len(examples) < 5:
                active = [SHORT_NAMES[k] for k in range(14) if mh[k] == 1]
                examples.append({
                    'idx': idx,
                    'labels': active,
                    'keywords': matched_keywords,
                    'text': str(row['Chat History'])[:200],
                })

    suspicious_counts[check_name] = count
    print(f"  Found: {count} suspicious conversations")

    for ex in examples:
        print(f"\n  Row {ex['idx']} | Labels: {', '.join(ex['labels'])}")
        print(f"  Matched keywords: {ex['keywords']}")
        print(f"  Text: {ex['text']}...")

# ============================================================================
# 5. L9 + L12 OVERLAP DEEP DIVE
# ============================================================================
print("\n" + "=" * 80)
print("5. L9 (CL dịch vụ) + L12 (Hỗ trợ KT) OVERLAP DEEP DIVE")
print("=" * 80)

has_9 = mh_matrix[:, 9] == 1
has_12 = mh_matrix[:, 12] == 1
both_9_12 = has_9 & has_12
both_indices = np.where(both_9_12)[0]

print(f"Total overlap L9+L12: {both_9_12.sum()}")

# Check what other labels they have
if len(both_indices) > 0:
    other_label_counts = defaultdict(int)
    for idx in both_indices:
        mh = df_valid.iloc[idx]['multi_hot']
        for k in range(14):
            if mh[k] == 1 and k not in (9, 12):
                other_label_counts[k] += 1

    if other_label_counts:
        print("\nOther labels co-occurring with L9+L12:")
        for k, cnt in sorted(other_label_counts.items(), key=lambda x: -x[1]):
            print(f"  L{k} ({SHORT_NAMES[k]}): {cnt}")

    # Keyword analysis on L9+L12 overlap
    tech_keywords = [r'cài đặt', r'cấu hình', r'hướng dẫn', r'thiết lập', r'setup',
                     r'cách.*cài', r'làm sao.*cài', r'hỗ trợ.*kỹ thuật']
    quality_keywords = [r'chậm', r'yếu', r'lag', r'không ổn', r'chập chờn',
                        r'tốc độ', r'đứt', r'mất kết nối']
    broken_keywords = [r'hỏng', r'không hoạt động', r'mất', r'hư', r'lỗi',
                       r'không dùng được', r'không sử dụng']

    tech_count = 0
    quality_count = 0
    broken_count = 0
    ambiguous_count = 0

    for idx in both_indices:
        text = df_valid.iloc[idx]['text_lower']
        has_tech = any(re.search(kw, text) for kw in tech_keywords)
        has_quality = any(re.search(kw, text) for kw in quality_keywords)
        has_broken = any(re.search(kw, text) for kw in broken_keywords)

        if has_tech and not has_quality and not has_broken:
            tech_count += 1
        elif has_quality and not has_tech:
            quality_count += 1
        elif has_broken:
            broken_count += 1
        else:
            ambiguous_count += 1

    print(f"\nKeyword-based categorization of L9+L12 overlap ({len(both_indices)} total):")
    print(f"  Pure technical support: {tech_count} (maybe should be only L12)")
    print(f"  Quality complaint:      {quality_count} (maybe should be only L9)")
    print(f"  Broken/failure:         {broken_count} (maybe should be L13)")
    print(f"  Ambiguous/mixed:        {ambiguous_count}")

    # Print a few examples from each category
    print("\n  Sample L9+L12 conversations:")
    sample_indices = random.sample(list(both_indices), min(8, len(both_indices)))
    for idx in sample_indices:
        row = df_valid.iloc[idx]
        text = str(row['Chat History'])[:250]
        active = [SHORT_NAMES[k] for k in range(14) if row['multi_hot'][k] == 1]
        print(f"\n  Row {idx} | Labels: {', '.join(active)}")
        print(f"  Text: {text}...")

# ============================================================================
# 6. EXTRA CONFUSABLE PAIRS (quick overlap counts)
# ============================================================================
print("\n" + "=" * 80)
print("6. ADDITIONAL CONFUSABLE PAIRS (overlap counts)")
print("=" * 80)

for la, lb, pair_name in EXTRA_PAIRS:
    has_a = mh_matrix[:, la] == 1
    has_b = mh_matrix[:, lb] == 1
    both = (has_a & has_b).sum()
    only_a = (has_a & ~has_b).sum()
    only_b = (~has_a & has_b).sum()
    total = both + only_a + only_b
    overlap_pct = both / total * 100 if total > 0 else 0
    print(f"  L{la}({SHORT_NAMES[la]}) vs L{lb}({SHORT_NAMES[lb]}): "
          f"both={both}, onlyA={only_a}, onlyB={only_b}, overlap={overlap_pct:.1f}%")

# ============================================================================
# 7. SINGLE-LABEL vs MULTI-LABEL QUALITY
# ============================================================================
print("\n" + "=" * 80)
print("7. SINGLE-LABEL vs MULTI-LABEL DISTRIBUTION BY LABEL")
print("=" * 80)

for i in range(14):
    has_label = mh_matrix[:, i] == 1
    total = has_label.sum()
    single = (has_label & (mh_matrix.sum(axis=1) == 1)).sum()
    multi = total - single
    print(f"  L{i:2d} ({SHORT_NAMES[i]:15s}): total={total:4d}, "
          f"single={single:4d} ({single/total*100:5.1f}%), "
          f"multi={multi:4d} ({multi/total*100:5.1f}%)")

# ============================================================================
# 8. LABELS WITH YÊU CẦU THAY ĐỔI (L4 overlap with changing gói cước)
# ============================================================================
print("\n" + "=" * 80)
print("8. L4 (Thay đổi TT) LABEL AMBIGUITY CHECK")
print("=" * 80)
print("Note: L4 covers BOTH 'thay đổi thông tin KH' AND 'thay đổi gói cước'")
print("The dataset also has a separate label 'Yêu cầu thay đổi gói cước, gói dịch vụ'")
print("which maps outside the 14 topics. Checking if this causes confusion.\n")

# Check for the extra label in original data
extra_change_label = "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ"
has_extra = 0
has_extra_and_l4 = 0
has_extra_no_l4 = 0

for _, row in df.iterrows():
    labels_str = str(row['Labels'])
    individual_labels = [l.strip() for l in labels_str.split('|')]
    has_this_extra = extra_change_label in individual_labels
    has_this_l4 = TOPICS[4] in individual_labels

    if has_this_extra:
        has_extra += 1
        if has_this_l4:
            has_extra_and_l4 += 1
        else:
            has_extra_no_l4 += 1

print(f"Rows with '{extra_change_label}': {has_extra}")
print(f"  + also has L4: {has_extra_and_l4}")
print(f"  + WITHOUT L4:  {has_extra_no_l4} (these get L4=0, may be missed)")

# ============================================================================
# 9. SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("9. SUMMARY - ANNOTATION QUALITY ISSUES")
print("=" * 80)

print("\n--- A) Confusable Pair Overlap (high overlap = potential confusion) ---")
for la, lb, pair_name in CONFUSABLE_PAIRS:
    both = ((mh_matrix[:, la] == 1) & (mh_matrix[:, lb] == 1)).sum()
    total_either = ((mh_matrix[:, la] == 1) | (mh_matrix[:, lb] == 1)).sum()
    jaccard = both / total_either if total_either > 0 else 0
    print(f"  {pair_name}: {both} overlaps (Jaccard={jaccard:.3f})")

print("\n--- B) Keyword-Based Suspicious Labels ---")
total_suspicious = 0
for check_name, count in suspicious_counts.items():
    desc_short = checks[check_name]['desc'].split(' but ')[0][:60]
    print(f"  {check_name}: {count} conversations")
    total_suspicious += count
print(f"  TOTAL suspicious: {total_suspicious}")

print("\n--- C) Dropped Labels (outside 14 topics) ---")
# Count how many rows have labels that get dropped
all_individual_labels = set()
for labels_str in df['Labels']:
    for l in str(labels_str).split('|'):
        l = l.strip()
        if l and l not in TOPICS:
            all_individual_labels.add(l)

print(f"Labels outside 14 topics ({len(all_individual_labels)}):")
for l in sorted(all_individual_labels):
    count = 0
    for labels_str in df['Labels']:
        if l in str(labels_str):
            count += 1
    print(f"  '{l}': {count} rows")

dropped_count = 0
for _, row in df.iterrows():
    labels_str = str(row['Labels'])
    individual_labels = [l.strip() for l in labels_str.split('|')]
    has_dropped = any(l not in TOPICS and l for l in individual_labels)
    if has_dropped:
        dropped_count += 1
print(f"\nTotal rows with at least one dropped label: {dropped_count}")
print(f"Of these, {n_invalid} have ALL labels dropped (completely removed from training)")

print("\n--- D) Recommendations ---")
print("""
1. L1 (SPDV chung) vs L2 (SPDV thuê bao):
   - High overlap suggests annotators struggle to distinguish 'general product query'
     vs 'subscriber-specific query'. Consider clearer annotation guidelines.
   - Keyword check: conversations mentioning personal references ('của tôi', 'số tôi')
     while labeled L1-only may need L2.

2. L3 (Đăng ký mới) vs L5 (Gia hạn):
   - Conversations with 'gia hạn/hết hạn' but labeled L3 WITHOUT L5 are likely mislabeled.
   - These should be reviewed and potentially relabeled.

3. L9 (CL dịch vụ) vs L13 (Báo hỏng):
   - The boundary between 'service quality degradation' and 'complete outage' is fuzzy.
   - Conversations with 'mất hoàn toàn/không hoạt động' labeled L9-only should be L13.

4. L9 (CL dịch vụ) vs L12 (Hỗ trợ KT):
   - Very high overlap (~130). Many conversations are genuinely multi-topic
     (complaint + request for help), but some may be mislabeled.

5. Dropped labels ('Yêu cầu thay đổi gói cước', 'ví VNPT Money', etc.):
   - These are silently ignored during training. If 'thay đổi gói cước' should map to L4,
     consider adding explicit mapping in labels_to_multi_hot().

6. Consider re-annotating the ~{} suspicious conversations identified by keyword rules.
""".format(total_suspicious))

print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
