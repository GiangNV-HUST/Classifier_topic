"""
Kiểm tra chất lượng nhãn dữ liệu DataClean_Combined_FINAL.xlsx
Phát hiện các trường hợp nhãn nhập nhằng / mâu thuẫn / nghi vấn sai nhãn.

Các kiểm tra:
1. Label distribution & co-occurrence matrix
2. Confusable pairs: 1↔2, 3↔5, 9↔10↔13, 12↔13, 6↔7
3. Keyword-based mismatch detection (nhãn không khớp keyword)
4. Duplicate/near-duplicate texts with different labels
5. Very short texts (< 50 chars) - khó phân loại
6. Samples có nhiều labels bất thường
"""

import pandas as pd
import numpy as np
import re
import unicodedata
import sys
import io
from collections import Counter, defaultdict
from itertools import combinations

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_PATH = r"c:\Users\GIANG\OneDrive - Hanoi University of Science and Technology\Documents\VNPT_Media_Software\Classifier_topic\data\DataClean_Combined_FINAL.xlsx"

TOPICS = [
    "Khách hàng tra cứu thông tin thẻ cào",                                # 0
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",                 # 1
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",# 2
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",                # 3
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước", # 4
    "Khách hàng có nhu cầu gia hạn",                                       # 5
    "Khách hàng có nhu cầu khôi phục dịch vụ",                             # 6
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",                    # 7
    "Khách hàng phản ánh về chất lượng phục vụ",                           # 8
    "Khách hàng phản ánh về chất lượng dịch vụ",                           # 9
    "Khách hàng phản ánh về chất lượng mạng",                              # 10
    "Khách hàng phản ánh về cước",                                          # 11
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",                                 # 12
    "Khách hàng báo hỏng dịch vụ",                                         # 13
]

SHORT = [
    "Thẻ cào", "SPDV chung", "SPDV thuê bao", "Đăng ký mới",
    "Thay đổi TT", "Gia hạn", "Khôi phục", "Cắt hủy",
    "CL phục vụ", "CL dịch vụ", "CL mạng", "Cước",
    "Hỗ trợ KT", "Báo hỏng"
]

# Keywords that STRONGLY indicate a specific label
DISCRIMINATIVE_KEYWORDS = {
    0: {"must_have": ["thẻ cào", "nạp thẻ", "mã thẻ", "thẻ không nạp"], "name": "Thẻ cào"},
    1: {"must_have": ["gói nào", "giá bao nhiêu", "có gói nào", "danh sách gói"], "name": "SPDV chung"},
    2: {"must_have": ["của tôi", "số tôi", "gói đang sử dụng", "dung lượng còn", "gói hiện tại"], "name": "SPDV thuê bao"},
    3: {"must_have": ["lắp đặt mới", "lắp mới", "mở mới", "lắp mạng", "chưa có internet"], "name": "Đăng ký mới"},
    5: {"must_have": ["gia hạn", "hết hạn", "tái tục", "duy trì"], "name": "Gia hạn"},
    6: {"must_have": ["khôi phục", "mở lại"], "name": "Khôi phục"},
    7: {"must_have": ["cắt hủy", "thanh lý", "hủy dịch vụ", "ngừng sử dụng"], "name": "Cắt hủy"},
    10: {"must_have": ["sóng yếu", "mất sóng", "4g", "3g", "5g", "phủ sóng", "di động"], "name": "CL mạng"},
    13: {"must_have": ["báo hỏng", "mất kết nối", "modem không lên", "đứt cáp", "không hoạt động"], "name": "Báo hỏng"},
}

# Confusable pairs to check
CONFUSABLE_PAIRS = [
    (1, 2, "SPDV chung vs SPDV thuê bao"),
    (3, 5, "Đăng ký mới vs Gia hạn"),
    (9, 10, "CL dịch vụ vs CL mạng"),
    (9, 13, "CL dịch vụ vs Báo hỏng"),
    (10, 13, "CL mạng vs Báo hỏng"),
    (12, 13, "Hỗ trợ KT vs Báo hỏng"),
    (6, 7, "Khôi phục vs Cắt hủy"),
]


def load_data():
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    df["label_list"] = df["Labels"].astype(str).apply(
        lambda x: [l.strip() for l in x.split("|") if l.strip()]
    )
    df["label_count"] = df["label_list"].apply(len)
    df["text"] = df["Chat History"].astype(str)
    df["text_lower"] = df["text"].apply(lambda x: unicodedata.normalize('NFC', x.lower()))
    df["text_len"] = df["text"].apply(len)

    # Map label names to indices
    label_to_idx = {t: i for i, t in enumerate(TOPICS)}
    df["label_indices"] = df["label_list"].apply(
        lambda labels: sorted([label_to_idx[l] for l in labels if l in label_to_idx])
    )
    # Check for unknown labels
    all_labels = set(l for labels in df["label_list"] for l in labels)
    unknown = all_labels - set(TOPICS)
    if unknown:
        print(f"\n⚠️  UNKNOWN LABELS found: {unknown}")

    return df


def check_label_distribution(df):
    print("\n" + "=" * 90)
    print("1. LABEL DISTRIBUTION")
    print("=" * 90)

    label_counts = Counter()
    for indices in df["label_indices"]:
        for idx in indices:
            label_counts[idx] += 1

    for i in range(14):
        bar = "█" * (label_counts.get(i, 0) // 20)
        print(f"  [{i:>2}] {SHORT[i]:<15} {label_counts.get(i, 0):>5}  {bar}")

    print(f"\n  Total samples: {len(df)}")
    print(f"  Label count distribution:")
    for cnt, num in sorted(df["label_count"].value_counts().items()):
        print(f"    {cnt} labels: {num} samples ({num/len(df)*100:.1f}%)")


def check_cooccurrence(df):
    print("\n" + "=" * 90)
    print("2. LABEL CO-OCCURRENCE MATRIX (top pairs)")
    print("=" * 90)

    cooccur = np.zeros((14, 14), dtype=int)
    for indices in df["label_indices"]:
        for i, j in combinations(indices, 2):
            cooccur[i][j] += 1
            cooccur[j][i] += 1

    # Get top co-occurring pairs
    pairs = []
    for i in range(14):
        for j in range(i+1, 14):
            if cooccur[i][j] > 0:
                pairs.append((cooccur[i][j], i, j))

    pairs.sort(reverse=True)
    print(f"\n  Top 20 co-occurring label pairs:")
    for count, i, j in pairs[:20]:
        marker = " ⚠️  CONFUSABLE" if (i, j) in [(a, b) for a, b, _ in CONFUSABLE_PAIRS] else ""
        print(f"    [{i:>2}] {SHORT[i]:<15} + [{j:>2}] {SHORT[j]:<15} = {count:>4}{marker}")


def check_confusable_pairs(df):
    print("\n" + "=" * 90)
    print("3. CONFUSABLE PAIR ANALYSIS")
    print("=" * 90)

    for label_a, label_b, name in CONFUSABLE_PAIRS:
        # Samples with BOTH labels
        both = df[df["label_indices"].apply(lambda x: label_a in x and label_b in x)]
        # Samples with ONLY label_a
        only_a = df[df["label_indices"].apply(lambda x: label_a in x and label_b not in x)]
        # Samples with ONLY label_b
        only_b = df[df["label_indices"].apply(lambda x: label_b in x and label_a not in x)]

        print(f"\n  --- {name} ---")
        print(f"  Only [{label_a}] {SHORT[label_a]}: {len(only_a)}")
        print(f"  Only [{label_b}] {SHORT[label_b]}: {len(only_b)}")
        print(f"  BOTH [{label_a}]+[{label_b}]: {len(both)}")

        if len(both) > 0:
            print(f"\n  ⚠️  {len(both)} samples có CẢ HAI nhãn — cần kiểm tra:")
            for idx, row in both.head(5).iterrows():
                text_preview = row["text"][:150].replace("\n", " ")
                print(f"    Row {idx}: {text_preview}...")
                print(f"      Labels: {row['label_list']}")


def check_keyword_mismatch(df):
    print("\n" + "=" * 90)
    print("4. KEYWORD-BASED MISMATCH DETECTION")
    print("=" * 90)
    print("  (Samples where keywords strongly suggest a different label)")

    mismatches = []

    for idx, row in df.iterrows():
        text = row["text_lower"]
        current_labels = set(row["label_indices"])

        for label_id, info in DISCRIMINATIVE_KEYWORDS.items():
            has_keyword = any(kw in text for kw in info["must_have"])

            if has_keyword and label_id not in current_labels:
                # Found keywords but label is missing
                matched_kw = [kw for kw in info["must_have"] if kw in text]
                mismatches.append({
                    "row": idx,
                    "expected_label": label_id,
                    "expected_name": info["name"],
                    "current_labels": [SHORT[i] for i in current_labels],
                    "matched_keywords": matched_kw,
                    "text_preview": row["text"][:120].replace("\n", " "),
                })

    # Group by expected label
    by_label = defaultdict(list)
    for m in mismatches:
        by_label[m["expected_label"]].append(m)

    total_mismatch = len(mismatches)
    print(f"\n  Total keyword mismatches: {total_mismatch}")

    for label_id in sorted(by_label.keys()):
        items = by_label[label_id]
        print(f"\n  --- Missing label [{label_id}] {SHORT[label_id]} ({len(items)} cases) ---")
        for m in items[:3]:  # Show top 3 examples
            print(f"    Row {m['row']}: keywords={m['matched_keywords']}")
            print(f"      Current labels: {m['current_labels']}")
            print(f"      Text: {m['text_preview']}...")


def check_exclusive_conflicts(df):
    print("\n" + "=" * 90)
    print("5. MUTUALLY EXCLUSIVE LABEL CONFLICTS")
    print("=" * 90)

    exclusive_pairs = [
        (3, 5, "Đăng ký mới + Gia hạn (logical conflict)"),
        (6, 7, "Khôi phục + Cắt hủy (logical conflict)"),
    ]

    for a, b, desc in exclusive_pairs:
        conflicts = df[df["label_indices"].apply(lambda x: a in x and b in x)]
        print(f"\n  {desc}: {len(conflicts)} samples")
        for idx, row in conflicts.head(5).iterrows():
            text_preview = row["text"][:150].replace("\n", " ")
            print(f"    Row {idx}: {text_preview}...")
            print(f"      Labels: {[SHORT[i] for i in row['label_indices']]}")


def check_short_texts(df):
    print("\n" + "=" * 90)
    print("6. VERY SHORT TEXTS (< 80 chars)")
    print("=" * 90)

    short = df[df["text_len"] < 80]
    print(f"  Found {len(short)} texts shorter than 80 characters")

    if len(short) > 0:
        for idx, row in short.head(10).iterrows():
            print(f"    Row {idx} ({row['text_len']} chars): \"{row['text'][:80]}\"")
            print(f"      Labels: {[SHORT[i] for i in row['label_indices']]}")


def check_high_label_count(df):
    print("\n" + "=" * 90)
    print("7. SAMPLES WITH MANY LABELS (≥4)")
    print("=" * 90)

    many = df[df["label_count"] >= 4].sort_values("label_count", ascending=False)
    print(f"  Found {len(many)} samples with ≥4 labels")

    for idx, row in many.head(10).iterrows():
        text_preview = row["text"][:120].replace("\n", " ")
        labels = [SHORT[i] for i in row["label_indices"]]
        print(f"    Row {idx} ({row['label_count']} labels): {labels}")
        print(f"      Text: {text_preview}...")


def check_duplicate_texts(df):
    print("\n" + "=" * 90)
    print("8. DUPLICATE/NEAR-DUPLICATE TEXTS WITH DIFFERENT LABELS")
    print("=" * 90)

    # Exact duplicates
    # Normalize: lowercase, strip whitespace
    df["text_norm"] = df["text_lower"].apply(lambda x: re.sub(r'\s+', ' ', x).strip())

    dup_groups = df.groupby("text_norm").filter(lambda x: len(x) > 1)

    if len(dup_groups) == 0:
        print("  No exact duplicate texts found.")
        return

    # Check if duplicates have different labels
    conflicts = 0
    seen = set()
    for text_norm, group in df.groupby("text_norm"):
        if len(group) < 2:
            continue
        if text_norm in seen:
            continue
        seen.add(text_norm)

        label_sets = [frozenset(row["label_indices"]) for _, row in group.iterrows()]
        if len(set(label_sets)) > 1:
            conflicts += 1
            if conflicts <= 10:
                print(f"\n  ⚠️  Duplicate text with DIFFERENT labels:")
                text_preview = group.iloc[0]["text"][:120].replace("\n", " ")
                print(f"    Text: {text_preview}...")
                for _, row in group.iterrows():
                    print(f"      Row {row.name}: {[SHORT[i] for i in row['label_indices']]}")

    total_dups = len(seen)
    print(f"\n  Total duplicate text groups: {total_dups}")
    print(f"  Groups with INCONSISTENT labels: {conflicts}")


def check_label1_vs_label2_detail(df):
    """Deep dive into Label 1 (SPDV chung) vs Label 2 (SPDV thuê bao)"""
    print("\n" + "=" * 90)
    print("9. DEEP DIVE: Label 1 (SPDV chung) vs Label 2 (SPDV thuê bao)")
    print("=" * 90)

    # Samples labeled as 1 but containing subscriber-specific keywords
    label1_only = df[df["label_indices"].apply(lambda x: 1 in x and 2 not in x)]

    subscriber_kw = ["của tôi", "số tôi", "thuê bao của", "tài khoản tôi",
                     "gói tôi đang", "gói đang sử dụng", "dung lượng còn",
                     "đang dùng gói", "gói hiện tại"]

    suspect_1 = []
    for idx, row in label1_only.iterrows():
        text = row["text_lower"]
        matched = [kw for kw in subscriber_kw if kw in text]
        if matched:
            suspect_1.append((idx, matched, row["text"][:150].replace("\n", " ")))

    print(f"\n  Label 1 (SPDV chung) with subscriber keywords → should be Label 2?: {len(suspect_1)}")
    for idx, kws, preview in suspect_1[:8]:
        print(f"    Row {idx}: keywords={kws}")
        print(f"      {preview}...")

    # Samples labeled as 2 but containing general-query keywords
    label2_only = df[df["label_indices"].apply(lambda x: 2 in x and 1 not in x)]

    general_kw = ["gói nào", "giá bao nhiêu", "có gói nào", "danh sách gói",
                  "so sánh gói", "điều kiện"]

    suspect_2 = []
    for idx, row in label2_only.iterrows():
        text = row["text_lower"]
        matched = [kw for kw in general_kw if kw in text]
        if matched and not any(kw in text for kw in subscriber_kw):
            suspect_2.append((idx, matched, row["text"][:150].replace("\n", " ")))

    print(f"\n  Label 2 (SPDV thuê bao) with general keywords → should be Label 1?: {len(suspect_2)}")
    for idx, kws, preview in suspect_2[:8]:
        print(f"    Row {idx}: keywords={kws}")
        print(f"      {preview}...")


def check_label9_10_13_detail(df):
    """Deep dive into Label 9/10/13 confusion"""
    print("\n" + "=" * 90)
    print("10. DEEP DIVE: Label 9 (CL dịch vụ) vs 10 (CL mạng) vs 13 (Báo hỏng)")
    print("=" * 90)

    mobile_kw = ["sóng yếu", "mất sóng", "4g", "3g", "5g", "di động", "phủ sóng"]
    outage_kw = ["mất kết nối", "modem không lên", "đứt cáp", "mất hoàn toàn",
                 "không hoạt động", "mất hẳn", "báo hỏng", "modem hỏng"]

    # Label 9 but has mobile keywords → should be 10?
    label9_only = df[df["label_indices"].apply(lambda x: 9 in x and 10 not in x)]
    suspect_9_to_10 = []
    for idx, row in label9_only.iterrows():
        text = row["text_lower"]
        matched = [kw for kw in mobile_kw if kw in text]
        if matched:
            suspect_9_to_10.append((idx, matched, row["text"][:150].replace("\n", " ")))

    print(f"\n  Label 9 (CL dịch vụ) with mobile keywords → should be Label 10?: {len(suspect_9_to_10)}")
    for idx, kws, preview in suspect_9_to_10[:5]:
        print(f"    Row {idx}: keywords={kws}")
        print(f"      {preview}...")

    # Label 9 but has outage keywords → should be 13?
    suspect_9_to_13 = []
    for idx, row in label9_only.iterrows():
        text = row["text_lower"]
        matched = [kw for kw in outage_kw if kw in text]
        if matched:
            suspect_9_to_13.append((idx, matched, row["text"][:150].replace("\n", " ")))

    print(f"\n  Label 9 (CL dịch vụ) with outage keywords → should be Label 13?: {len(suspect_9_to_13)}")
    for idx, kws, preview in suspect_9_to_13[:5]:
        print(f"    Row {idx}: keywords={kws}")
        print(f"      {preview}...")

    # Label 12 but has outage keywords → should be 13?
    label12_only = df[df["label_indices"].apply(lambda x: 12 in x and 13 not in x)]
    suspect_12_to_13 = []
    for idx, row in label12_only.iterrows():
        text = row["text_lower"]
        matched = [kw for kw in outage_kw if kw in text]
        if matched:
            suspect_12_to_13.append((idx, matched, row["text"][:150].replace("\n", " ")))

    print(f"\n  Label 12 (Hỗ trợ KT) with outage keywords → should be Label 13?: {len(suspect_12_to_13)}")
    for idx, kws, preview in suspect_12_to_13[:5]:
        print(f"    Row {idx}: keywords={kws}")
        print(f"      {preview}...")


if __name__ == "__main__":
    print("=" * 90)
    print("DATA QUALITY CHECK - DataClean_Combined_FINAL.xlsx")
    print("=" * 90)

    df = load_data()

    check_label_distribution(df)
    check_cooccurrence(df)
    check_confusable_pairs(df)
    check_keyword_mismatch(df)
    check_exclusive_conflicts(df)
    check_short_texts(df)
    check_high_label_count(df)
    check_duplicate_texts(df)
    check_label1_vs_label2_detail(df)
    check_label9_10_13_detail(df)

    print("\n" + "=" * 90)
    print("DONE - Review findings above")
    print("=" * 90)
