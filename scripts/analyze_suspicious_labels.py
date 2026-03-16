"""
Analyze relabeled dataset for suspicious annotations that may need further relabeling.
Focuses on weak labels: L1 (F1=0.41), L2 (F1=0.34), L3 (F1=0.36), L9 (F1=0.39)
"""

import pandas as pd
import re
import sys
import io
from collections import Counter

# Fix Windows console encoding for Vietnamese text
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH = r"c:\Users\GIANG\OneDrive - Hanoi University of Science and Technology\Documents\VNPT_Media_Software\Classifier_topic\data\DataClean_Combined_FINAL_relabeled.xlsx"

TOPIC_SHORT = [
    "Thẻ cào",       # 0
    "SPDV chung",    # 1
    "SPDV thuê bao", # 2
    "Đăng ký mới",   # 3
    "Thay đổi TT",   # 4
    "Gia hạn",       # 5
    "Khôi phục",     # 6
    "Cắt hủy",       # 7
    "CL phục vụ",    # 8
    "CL dịch vụ",    # 9
    "CL mạng",       # 10
    "Cước",          # 11
    "Hỗ trợ KT",     # 12
    "Báo hỏng",      # 13
]

# ── Helpers ─────────────────────────────────────────────────────────────────

TOPICS_FULL = [
    "Khách hàng tra cứu thông tin thẻ cào",                                                                    # 0
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",                                                     # 1
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",                                    # 2
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",                                                     # 3
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",             # 4
    "Khách hàng có nhu cầu gia hạn",                                                                            # 5
    "Khách hàng có nhu cầu khôi phục dịch vụ",                                                                  # 6
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",                                                         # 7
    "Khách hàng phản ánh về chất lượng phục vụ",                                                                # 8
    "Khách hàng phản ánh về chất lượng dịch vụ",                                                                # 9
    "Khách hàng phản ánh về chất lượng mạng",                                                                   # 10
    "Khách hàng phản ánh về cước",                                                                              # 11
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",                                                                      # 12
    "Khách hàng báo hỏng dịch vụ",                                                                              # 13
]
TOPIC_TO_IDX = {t.strip(): i for i, t in enumerate(TOPICS_FULL)}


def parse_labels(label_str):
    """Parse pipe-separated label string into set of ints."""
    if pd.isna(label_str):
        return set()
    parts = str(label_str).split("|")
    result = set()
    for p in parts:
        p = p.strip()
        if p in TOPIC_TO_IDX:
            result.add(TOPIC_TO_IDX[p])
        elif p.isdigit():
            result.add(int(p))
        else:
            # Fuzzy match
            for topic, idx in TOPIC_TO_IDX.items():
                if p in topic or topic in p:
                    result.add(idx)
                    break
    return result


def extract_customer_text(chat_history):
    """Extract only customer lines from chat history."""
    if pd.isna(chat_history):
        return ""
    lines = str(chat_history).split("\n")
    customer_lines = []
    for line in lines:
        line = line.strip()
        if line.startswith("[Khách]:") or line.startswith("[Khách]:"):
            text = line.split(":", 1)[1].strip() if ":" in line else ""
            # Skip very short noise
            if len(text) > 5:
                customer_lines.append(text)
    return " | ".join(customer_lines)


def truncate_text(text, max_len=200):
    """Truncate text for display."""
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def label_set_str(labels):
    """Convert label set to readable string."""
    return ", ".join(f"L{l}({TOPIC_SHORT[l]})" for l in sorted(labels))


def print_section(title, count, samples, suggestion):
    """Print a section of results."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"  Count: {count} conversations")
    print(f"  Suggestion: {suggestion}")
    print(f"{'='*80}")
    if count == 0:
        print("  (No suspicious cases found)")
        return
    for i, (idx, labels, text) in enumerate(samples[:5]):
        print(f"\n  Sample {i+1} (row {idx}):")
        print(f"    Labels: {label_set_str(labels)}")
        print(f"    Customer: {truncate_text(text)}")
    if count > 5:
        print(f"\n  ... and {count - 5} more")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_excel(DATA_PATH)
    print(f"Total conversations: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # Show first few label values to understand format
    print(f"\nSample Labels values:")
    for val in df["Labels"].dropna().unique()[:5]:
        print(f"  '{val}'")

    # Parse labels
    df["label_set"] = df["Labels"].apply(parse_labels)
    df["customer_text"] = df["Chat History"].apply(extract_customer_text)

    # Verify parsing
    all_labels = Counter()
    for ls in df["label_set"]:
        for l in ls:
            all_labels[l] += 1
    print(f"\nLabel distribution:")
    for i in range(14):
        print(f"  L{i:2d} ({TOPIC_SHORT[i]:15s}): {all_labels[i]:5d}")

    # ── Check (a): L3 without L1 or L2 ─────────────────────────────────────
    mask_a = df["label_set"].apply(lambda s: 3 in s and 1 not in s and 2 not in s)
    rows_a = df[mask_a]
    samples_a = [(idx, row["label_set"], row["customer_text"]) for idx, row in rows_a.iterrows()]

    # Check for product inquiry keywords in L3-only conversations
    product_keywords = ["gói", "cước", "giá", "bao nhiêu", "ưu đãi", "khuyến mãi", "data", "dung lượng",
                       "internet", "mytv", "wifi", "fiber", "truyền hình", "sim", "4g", "5g"]
    suspicious_a = []
    for idx, row in rows_a.iterrows():
        text = row["customer_text"].lower()
        if any(kw in text for kw in product_keywords):
            suspicious_a.append((idx, row["label_set"], row["customer_text"]))

    print_section(
        "(a) L3 (Đăng ký mới) WITHOUT L1 or L2 — may need product inquiry label",
        len(suspicious_a),
        suspicious_a,
        "If customer asks about product info before registering, might need L1 or L2"
    )
    print(f"  Total L3 without L1/L2: {len(rows_a)}, of which {len(suspicious_a)} mention product keywords")

    # ── Check (b): L2 without L1 ───────────────────────────────────────────
    mask_b = df["label_set"].apply(lambda s: 2 in s and 1 not in s)
    rows_b = df[mask_b]
    samples_b = [(idx, row["label_set"], row["customer_text"]) for idx, row in rows_b.iterrows()]

    # Check: does the customer also ask general product questions?
    general_product_kw = ["gói nào", "có gói", "giới thiệu", "tư vấn", "loại nào", "gói gì",
                          "dịch vụ nào", "khuyến mãi", "ưu đãi gì", "giá bao nhiêu"]
    suspicious_b = []
    for idx, row in rows_b.iterrows():
        text = row["customer_text"].lower()
        if any(kw in text for kw in general_product_kw):
            suspicious_b.append((idx, row["label_set"], row["customer_text"]))

    print_section(
        "(b) L2 (SPDV thuê bao) WITHOUT L1 (SPDV chung) — check if L1 needed",
        len(rows_b),
        samples_b,
        "L2 queries about specific subscription may also involve general product info (L1)"
    )
    print(f"  Total L2 without L1: {len(rows_b)}")
    print(f"  Of which {len(suspicious_b)} also mention general product inquiry keywords")
    if suspicious_b:
        print(f"\n  Samples with general product keywords:")
        for i, (idx, labels, text) in enumerate(suspicious_b[:3]):
            print(f"    Sample {i+1} (row {idx}):")
            print(f"      Labels: {label_set_str(labels)}")
            print(f"      Customer: {truncate_text(text)}")

    # ── Check (c): L9 without L10 or L13 ───────────────────────────────────
    mask_c = df["label_set"].apply(lambda s: 9 in s and 10 not in s and 13 not in s)
    rows_c = df[mask_c]

    network_keywords = ["sóng", "mất sóng", "sóng yếu", "không gọi được", "gọi không được",
                       "mạng", "3g", "4g", "5g", "di động", "sim", "nhắn tin"]
    outage_keywords = ["mất", "hỏng", "không có", "đứt", "chết", "tắt", "không lên", "modem",
                      "không kết nối", "không vào được", "không xem được", "không dùng được",
                      "mất kết nối", "mất internet", "mất mạng", "mất wifi"]

    suspicious_c_network = []
    suspicious_c_outage = []
    for idx, row in rows_c.iterrows():
        text = row["customer_text"].lower()
        if any(kw in text for kw in network_keywords):
            suspicious_c_network.append((idx, row["label_set"], row["customer_text"]))
        if any(kw in text for kw in outage_keywords):
            suspicious_c_outage.append((idx, row["label_set"], row["customer_text"]))

    print_section(
        "(c) L9 (CL dịch vụ) WITHOUT L10/L13 — may need network or outage label",
        len(rows_c),
        samples_b[:0],  # no samples yet
        "Check if L10 (CL mạng) or L13 (Báo hỏng) should be added"
    )
    print(f"  Total L9 alone (no L10/L13): {len(rows_c)}")
    print(f"  With mobile/network keywords (might need L10): {len(suspicious_c_network)}")
    if suspicious_c_network:
        print(f"  Samples needing L10 (CL mạng):")
        for i, (idx, labels, text) in enumerate(suspicious_c_network[:3]):
            print(f"    Sample {i+1} (row {idx}):")
            print(f"      Labels: {label_set_str(labels)}")
            print(f"      Customer: {truncate_text(text)}")

    print(f"\n  With outage keywords (might need L13): {len(suspicious_c_outage)}")
    if suspicious_c_outage:
        print(f"  Samples needing L13 (Báo hỏng):")
        for i, (idx, labels, text) in enumerate(suspicious_c_outage[:3]):
            print(f"    Sample {i+1} (row {idx}):")
            print(f"      Labels: {label_set_str(labels)}")
            print(f"      Customer: {truncate_text(text)}")

    # ── Check (d): L12 without L9 or L13 ───────────────────────────────────
    mask_d = df["label_set"].apply(lambda s: 12 in s and 9 not in s and 13 not in s)
    rows_d = df[mask_d]

    quality_keywords = ["chậm", "lag", "giật", "đơ", "chất lượng", "kém", "tệ", "tồi",
                       "nhòe", "mờ", "không rõ", "trục trặc", "lỗi"]
    broken_keywords = ["hỏng", "mất", "chết", "đứt", "không hoạt động", "tắt",
                      "không lên", "không có", "mất kết nối"]

    suspicious_d_quality = []
    suspicious_d_broken = []
    for idx, row in rows_d.iterrows():
        text = row["customer_text"].lower()
        if any(kw in text for kw in quality_keywords):
            suspicious_d_quality.append((idx, row["label_set"], row["customer_text"]))
        if any(kw in text for kw in broken_keywords):
            suspicious_d_broken.append((idx, row["label_set"], row["customer_text"]))

    print_section(
        "(d) L12 (Hỗ trợ KT) WITHOUT L9 or L13 — may need quality/outage label",
        len(rows_d),
        samples_b[:0],
        "Check if L9 (CL dịch vụ) or L13 (Báo hỏng) should be added"
    )
    print(f"  Total L12 alone (no L9/L13): {len(rows_d)}")
    print(f"  With quality complaint keywords (might need L9): {len(suspicious_d_quality)}")
    if suspicious_d_quality:
        for i, (idx, labels, text) in enumerate(suspicious_d_quality[:3]):
            print(f"    Sample {i+1} (row {idx}):")
            print(f"      Labels: {label_set_str(labels)}")
            print(f"      Customer: {truncate_text(text)}")

    print(f"\n  With broken/outage keywords (might need L13): {len(suspicious_d_broken)}")
    if suspicious_d_broken:
        for i, (idx, labels, text) in enumerate(suspicious_d_broken[:3]):
            print(f"    Sample {i+1} (row {idx}):")
            print(f"      Labels: {label_set_str(labels)}")
            print(f"      Customer: {truncate_text(text)}")

    # ── Check (e): Single-label conversations ──────────────────────────────
    mask_e = df["label_set"].apply(lambda s: len(s) == 1)
    rows_e = df[mask_e]
    single_label_counts = Counter()
    for ls in rows_e["label_set"]:
        for l in ls:
            single_label_counts[l] += 1

    print(f"\n{'='*80}")
    print(f"  (e) SINGLE-LABEL conversations — might be missing co-labels")
    print(f"  Total single-label: {len(rows_e)} / {len(df)} ({100*len(rows_e)/len(df):.1f}%)")
    print(f"{'='*80}")
    print(f"  Single-label distribution:")
    for l in sorted(single_label_counts.keys()):
        total = all_labels[l]
        single = single_label_counts[l]
        pct = 100 * single / total if total > 0 else 0
        marker = " <<<" if pct > 60 else ""
        print(f"    L{l:2d} ({TOPIC_SHORT[l]:15s}): {single:4d} single / {total:4d} total = {pct:5.1f}% single{marker}")

    # For weak labels, show samples of single-label conversations
    weak_labels = [1, 2, 3, 9]
    for wl in weak_labels:
        mask_wl = df["label_set"].apply(lambda s: s == {wl})
        rows_wl = df[mask_wl]
        if len(rows_wl) > 0:
            print(f"\n  Samples of L{wl} ({TOPIC_SHORT[wl]}) as SOLE label:")
            for i, (idx, row) in enumerate(rows_wl.head(3).iterrows()):
                print(f"    Sample {i+1} (row {idx}):")
                print(f"      Customer: {truncate_text(row['customer_text'])}")

    # ── Check (f): L3 + L5 co-occurrence ───────────────────────────────────
    mask_f = df["label_set"].apply(lambda s: 3 in s and 5 in s)
    rows_f = df[mask_f]

    print(f"\n{'='*80}")
    print(f"  (f) L3 (Đăng ký) + L5 (Gia hạn) co-occurrence check")
    print(f"  Count: {len(rows_f)} conversations have BOTH L3 and L5")
    print(f"{'='*80}")

    # Check if these make sense - L3 is "register new" and L5 is "renew/extend"
    # They shouldn't usually co-occur unless conversation covers both topics
    suspicious_f = []
    for idx, row in rows_f.iterrows():
        text = row["customer_text"].lower()
        has_new = any(kw in text for kw in ["lắp đặt mới", "đăng ký mới", "mở mới", "lần đầu"])
        has_renew = any(kw in text for kw in ["gia hạn", "hết hạn", "duy trì", "tiếp tục"])
        if not (has_new and has_renew):
            suspicious_f.append((idx, row["label_set"], row["customer_text"], has_new, has_renew))

    print(f"  Suspicious (no clear evidence for both): {len(suspicious_f)}")
    for i, (idx, labels, text, has_new, has_renew) in enumerate(suspicious_f[:5]):
        print(f"\n  Sample {i+1} (row {idx}):")
        print(f"    Labels: {label_set_str(labels)}")
        print(f"    Has 'new' keyword: {has_new}, Has 'renew' keyword: {has_renew}")
        print(f"    Customer: {truncate_text(text)}")

    # ── Check (g): Labels that appear alone frequently with low F1 ─────────
    print(f"\n{'='*80}")
    print(f"  (g) Labels appearing alone frequently — systematic co-label analysis")
    print(f"{'='*80}")

    # Co-occurrence matrix
    print(f"\n  Co-occurrence counts for weak labels (L1, L2, L3, L9):")
    for wl in weak_labels:
        mask_wl = df["label_set"].apply(lambda s: wl in s)
        rows_wl = df[mask_wl]
        cooccur = Counter()
        for ls in rows_wl["label_set"]:
            for l in ls:
                if l != wl:
                    cooccur[l] += 1
        print(f"\n  L{wl} ({TOPIC_SHORT[wl]}) appears in {len(rows_wl)} convs. Top co-labels:")
        for l, c in cooccur.most_common(5):
            print(f"    with L{l:2d} ({TOPIC_SHORT[l]:15s}): {c:4d} ({100*c/len(rows_wl):.1f}%)")

    # ── Additional: Check L1 without L2 ────────────────────────────────────
    mask_extra = df["label_set"].apply(lambda s: 1 in s and 2 not in s)
    rows_extra = df[mask_extra]
    # Are there cases where L1 conversations mention specific subscription info?
    sub_keywords = ["thuê bao", "số điện thoại", "của tôi", "của em", "số tôi", "tài khoản",
                   "hợp đồng", "đang dùng", "đang sử dụng", "gói đang"]
    suspicious_extra = []
    for idx, row in rows_extra.iterrows():
        text = row["customer_text"].lower()
        if any(kw in text for kw in sub_keywords):
            suspicious_extra.append((idx, row["label_set"], row["customer_text"]))

    print(f"\n{'='*80}")
    print(f"  (EXTRA) L1 (SPDV chung) WITHOUT L2 — might need L2 if subscription-specific")
    print(f"  Total L1 without L2: {len(rows_extra)}")
    print(f"  With subscription-specific keywords: {len(suspicious_extra)}")
    print(f"{'='*80}")
    if suspicious_extra:
        for i, (idx, labels, text) in enumerate(suspicious_extra[:5]):
            print(f"  Sample {i+1} (row {idx}):")
            print(f"    Labels: {label_set_str(labels)}")
            print(f"    Customer: {truncate_text(text)}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  SUMMARY OF SUSPICIOUS PATTERNS")
    print(f"{'='*80}")
    print(f"  (a) L3 without L1/L2 (with product keywords): {len(suspicious_a)}")
    print(f"  (b) L2 without L1 (total): {len(rows_b)}, with general product kw: {len(suspicious_b)}")
    print(f"  (c) L9 without L10/L13: network kw={len(suspicious_c_network)}, outage kw={len(suspicious_c_outage)}")
    print(f"  (d) L12 without L9/L13: quality kw={len(suspicious_d_quality)}, outage kw={len(suspicious_d_broken)}")
    print(f"  (e) Single-label conversations: {len(rows_e)}")
    print(f"  (f) L3+L5 co-occurrence suspicious: {len(suspicious_f)} / {len(rows_f)}")
    print(f"  (g) See co-occurrence analysis above")
    print(f"  (EXTRA) L1 without L2 with sub keywords: {len(suspicious_extra)}")
    print(f"\n  Total potentially suspicious: ~{len(suspicious_a) + len(suspicious_b) + len(suspicious_c_network) + len(suspicious_c_outage) + len(suspicious_d_quality) + len(suspicious_d_broken) + len(suspicious_f) + len(suspicious_extra)} (with overlaps)")


if __name__ == "__main__":
    main()
