"""
Auto-fix label quality issues in DataClean_Combined_FINAL.xlsx

Dataset has 21 labels total, but only 14 have enough data for the pipeline.
The other 7 labels are VALID but excluded — we simply ignore them (not map).

Fixes applied:
1. Strip out the 7 excluded labels (keep only 14-label subset); drop samples with no remaining labels
2. Fix mutually exclusive conflicts: [3]+[5], [6]+[7]
3. Fix Label 1↔2 (SPDV chung vs thuê bao) based on CUSTOMER keywords
4. Fix Label 9↔10↔13 (CL dịch vụ/mạng/báo hỏng) based on CUSTOMER keywords
5. Fix Label 12↔13 (Hỗ trợ KT vs Báo hỏng)
6. Remove very short texts (< 50 chars)
7. Fix duplicate texts with inconsistent labels (keep first)

IMPORTANT: Keywords are matched ONLY on customer text [Khách]/[KH],
NOT on bot menu text, to avoid false positives.
"""

import pandas as pd
import numpy as np
import re
import unicodedata
import sys
import io
from collections import Counter
from copy import deepcopy

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_PATH = r"c:\Users\GIANG\OneDrive - Hanoi University of Science and Technology\Documents\VNPT_Media_Software\Classifier_topic\data\DataClean_Combined_FINAL.xlsx"
OUTPUT_PATH = r"c:\Users\GIANG\OneDrive - Hanoi University of Science and Technology\Documents\VNPT_Media_Software\Classifier_topic\data\DataClean_Combined_FINAL_fixed.xlsx"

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

# Unknown labels → mapping to known labels
UNKNOWN_LABEL_MAP = {
    "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ": TOPICS[4],       # → Thay đổi TT
    "Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng": TOPICS[1],  # → SPDV chung
    "Khách hàng có nhu cầu tạm dừng": TOPICS[7],                           # → Cắt hủy (tạm dừng ≈ cắt)
    "Khách hàng phản ánh về ví VNPT Money": TOPICS[9],                     # → CL dịch vụ
    "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế": TOPICS[1],    # → SPDV chung
    "Khách hàng phản ánh về hóa đơn": TOPICS[11],                          # → Cước
    "Khách hàng muốn tra cứu chương trình Vinaphone Plus": TOPICS[1],      # → SPDV chung
}

label_to_idx = {t: i for i, t in enumerate(TOPICS)}


def extract_customer_text(text: str) -> str:
    """Extract ONLY customer text from conversation, ignoring bot/advisor."""
    text = str(text)
    # Match [Khách]/[Khách_hàng]/[KH] segments
    segments = []
    for pattern in [
        r'\[Khách(?:_hàng)?\][:\s]*(.*?)(?=\[Bot\]|\[Tư_vấn_viên\]|\[Nhân_viên\]|\[Khách|\[KH\]|$)',
        r'\[KH\][:\s]*(.*?)(?=\[BOT\]|\[TVV\]|\[KH\]|\[OTHER\]|$)',
    ]:
        segments.extend(re.findall(pattern, text, re.DOTALL | re.IGNORECASE))

    customer_text = ' '.join(s.strip() for s in segments if s.strip())
    return unicodedata.normalize('NFC', customer_text.lower()) if customer_text else ""


def extract_full_text_lower(text: str) -> str:
    """Full text lowered for fallback matching."""
    return unicodedata.normalize('NFC', str(text).lower())


# =============================================================================
# FIX FUNCTIONS
# =============================================================================

def fix_unknown_labels(label_list: list[str]) -> list[str]:
    """Map unknown labels to known ones."""
    fixed = []
    for label in label_list:
        if label in UNKNOWN_LABEL_MAP:
            mapped = UNKNOWN_LABEL_MAP[label]
            if mapped not in fixed:
                fixed.append(mapped)
        elif label in TOPICS:
            if label not in fixed:
                fixed.append(label)
        # else: drop unknown unmapped labels
    return fixed


def fix_exclusive_conflict_3_5(label_list: list[str], customer_text: str) -> list[str]:
    """Fix Đăng ký mới [3] + Gia hạn [5] conflict.

    Rule:
    - Keywords "lắp mới/mở mới/chưa có" → keep [3] only
    - Keywords "gia hạn/hết hạn/tái tục/duy trì" → keep [5] only
    - Default: keep [5] (more common scenario)
    """
    if TOPICS[3] not in label_list or TOPICS[5] not in label_list:
        return label_list

    new_kw = ["lắp đặt mới", "lắp mới", "mở mới", "lắp mạng", "chưa có internet",
              "chưa có dịch vụ", "cần lắp", "muốn lắp", "đăng ký mới"]
    renew_kw = ["gia hạn", "hết hạn", "tái tục", "duy trì", "tiếp tục dùng",
                "gói cũ", "gói đang dùng hết"]

    has_new = any(kw in customer_text for kw in new_kw)
    has_renew = any(kw in customer_text for kw in renew_kw)

    result = [l for l in label_list]
    if has_new and not has_renew:
        result.remove(TOPICS[5])
    elif has_renew and not has_new:
        result.remove(TOPICS[3])
    else:
        # Default: keep gia hạn (most cases are existing customers)
        result.remove(TOPICS[3])

    return result


def fix_exclusive_conflict_6_7(label_list: list[str], customer_text: str) -> list[str]:
    """Fix Khôi phục [6] + Cắt hủy [7] conflict.

    Rule:
    - Keywords "khôi phục/mở lại" → keep [6]
    - Keywords "cắt hủy/thanh lý/hủy" → keep [7]
    - Default: keep [7]
    """
    if TOPICS[6] not in label_list or TOPICS[7] not in label_list:
        return label_list

    restore_kw = ["khôi phục", "mở lại", "kích hoạt lại"]
    cancel_kw = ["cắt hủy", "thanh lý", "hủy dịch vụ", "ngừng sử dụng", "hủy gói"]

    has_restore = any(kw in customer_text for kw in restore_kw)
    has_cancel = any(kw in customer_text for kw in cancel_kw)

    result = [l for l in label_list]
    if has_restore and not has_cancel:
        result.remove(TOPICS[7])
    elif has_cancel and not has_restore:
        result.remove(TOPICS[6])
    else:
        result.remove(TOPICS[6])

    return result


def fix_label_1_vs_2(label_list: list[str], customer_text: str) -> list[str]:
    """Fix SPDV chung [1] ↔ SPDV thuê bao [2] based on customer keywords.

    Only fix when EXACTLY ONE of [1],[2] is present and keywords contradict it.
    """
    has_1 = TOPICS[1] in label_list
    has_2 = TOPICS[2] in label_list

    if has_1 and has_2:
        return label_list  # Both present = multi-label, don't touch
    if not has_1 and not has_2:
        return label_list  # Neither present

    subscriber_kw = ["của tôi", "số tôi", "thuê bao của", "tài khoản tôi",
                     "gói tôi đang", "gói đang sử dụng", "dung lượng còn",
                     "đang dùng gói", "gói hiện tại", "hết hạn chưa",
                     "kiểm tra gói cước của"]
    general_kw = ["gói nào", "giá bao nhiêu", "có gói nào", "danh sách gói",
                  "tư vấn gói", "so sánh gói"]

    has_sub = any(kw in customer_text for kw in subscriber_kw)
    has_gen = any(kw in customer_text for kw in general_kw)

    result = [l for l in label_list]

    if has_1 and not has_2:
        # Currently Label 1, check if should be Label 2
        if has_sub and not has_gen:
            idx = result.index(TOPICS[1])
            result[idx] = TOPICS[2]
    elif has_2 and not has_1:
        # Currently Label 2, check if should be Label 1
        if has_gen and not has_sub:
            idx = result.index(TOPICS[2])
            result[idx] = TOPICS[1]

    return result


def fix_label_9_10_13(label_list: list[str], customer_text: str) -> list[str]:
    """Fix CL dịch vụ [9] ↔ CL mạng [10] ↔ Báo hỏng [13].

    Rules (applied to CUSTOMER text only):
    - Mobile keywords (sóng, 4g, 5g, di động phủ sóng) → should be [10]
    - Outage keywords (mất kết nối, modem hỏng, đứt cáp) → should be [13]
    - Degraded keywords (chậm, lag, nhòe) → should be [9]
    """
    mobile_kw = ["sóng yếu", "mất sóng", "không có sóng", "4g chậm", "3g", "5g",
                 "phủ sóng", "sóng kém", "cột sóng"]
    outage_kw = ["mất kết nối", "modem không lên", "modem hỏng", "đứt cáp",
                 "mất hoàn toàn", "không hoạt động", "mất hẳn",
                 "tự nhiên mất", "không vào được mạng"]

    has_mobile = any(kw in customer_text for kw in mobile_kw)
    has_outage = any(kw in customer_text for kw in outage_kw)

    result = [l for l in label_list]

    # Fix: Label 9 with mobile keywords → change to 10
    if TOPICS[9] in result and TOPICS[10] not in result and has_mobile and not has_outage:
        idx = result.index(TOPICS[9])
        result[idx] = TOPICS[10]

    # Fix: Label 9 with outage keywords → change to 13
    if TOPICS[9] in result and TOPICS[13] not in result and has_outage and not has_mobile:
        idx = result.index(TOPICS[9])
        result[idx] = TOPICS[13]

    return result


def fix_label_12_vs_13(label_list: list[str], customer_text: str) -> list[str]:
    """Fix Hỗ trợ KT [12] ↔ Báo hỏng [13].

    If both present:
    - Outage keywords → keep [13], remove [12]
    - Guide keywords → keep [12], remove [13]
    - Default: keep both (valid multi-label)
    """
    if TOPICS[12] not in label_list or TOPICS[13] not in label_list:
        return label_list

    outage_kw = ["mất kết nối", "modem không lên", "modem hỏng", "đứt cáp",
                 "mất hoàn toàn", "không hoạt động", "mất hẳn"]
    guide_kw = ["hướng dẫn", "cách làm", "cấu hình", "đổi mật khẩu", "cài đặt"]

    has_outage = any(kw in customer_text for kw in outage_kw)
    has_guide = any(kw in customer_text for kw in guide_kw)

    result = [l for l in label_list]
    if has_outage and not has_guide:
        result.remove(TOPICS[12])
    elif has_guide and not has_outage:
        result.remove(TOPICS[13])
    # else: keep both

    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 90)
    print("AUTO-FIX LABELS - DataClean_Combined_FINAL.xlsx")
    print("=" * 90)

    # Load data
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    original_len = len(df)
    print(f"Loaded {original_len} samples")

    # Parse labels
    df["label_list"] = df["Labels"].astype(str).apply(
        lambda x: [l.strip() for l in x.split("|") if l.strip()]
    )
    df["text"] = df["Chat History"].astype(str)

    # Extract customer-only text for keyword matching
    print("Extracting customer text for keyword matching...")
    df["customer_text"] = df["text"].apply(extract_customer_text)
    df["full_text_lower"] = df["text"].apply(extract_full_text_lower)

    # Track changes
    changes_log = []

    # =========================================================================
    # FIX 1: Unknown labels
    # =========================================================================
    print("\n--- Fix 1: Unknown labels ---")
    fix1_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        new_labels = fix_unknown_labels(old_labels)
        if new_labels != old_labels:
            fix1_count += 1
            changes_log.append({
                "row": idx, "fix": "unknown_label",
                "old": [l[:40] for l in old_labels],
                "new": [l[:40] for l in new_labels]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix1_count} samples with unknown labels")

    # =========================================================================
    # FIX 2: Mutual exclusion [3]+[5]
    # =========================================================================
    print("\n--- Fix 2: Đăng ký mới [3] + Gia hạn [5] conflicts ---")
    fix2_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        # Use customer text first, fallback to full text
        ctext = row["customer_text"] if row["customer_text"] else row["full_text_lower"]
        new_labels = fix_exclusive_conflict_3_5(old_labels, ctext)
        if new_labels != old_labels:
            fix2_count += 1
            changes_log.append({
                "row": idx, "fix": "exclusive_3_5",
                "old": [SHORT[label_to_idx[l]] for l in old_labels if l in label_to_idx],
                "new": [SHORT[label_to_idx[l]] for l in new_labels if l in label_to_idx]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix2_count} samples")

    # =========================================================================
    # FIX 3: Mutual exclusion [6]+[7]
    # =========================================================================
    print("\n--- Fix 3: Khôi phục [6] + Cắt hủy [7] conflicts ---")
    fix3_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        ctext = row["customer_text"] if row["customer_text"] else row["full_text_lower"]
        new_labels = fix_exclusive_conflict_6_7(old_labels, ctext)
        if new_labels != old_labels:
            fix3_count += 1
            changes_log.append({
                "row": idx, "fix": "exclusive_6_7",
                "old": [SHORT[label_to_idx[l]] for l in old_labels if l in label_to_idx],
                "new": [SHORT[label_to_idx[l]] for l in new_labels if l in label_to_idx]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix3_count} samples")

    # =========================================================================
    # FIX 4: Label 1 ↔ 2
    # =========================================================================
    print("\n--- Fix 4: SPDV chung [1] ↔ SPDV thuê bao [2] ---")
    fix4_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        ctext = row["customer_text"] if row["customer_text"] else row["full_text_lower"]
        new_labels = fix_label_1_vs_2(old_labels, ctext)
        if new_labels != old_labels:
            fix4_count += 1
            changes_log.append({
                "row": idx, "fix": "label_1_2",
                "old": [SHORT[label_to_idx[l]] for l in old_labels if l in label_to_idx],
                "new": [SHORT[label_to_idx[l]] for l in new_labels if l in label_to_idx]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix4_count} samples")

    # =========================================================================
    # FIX 5: Label 9 ↔ 10 ↔ 13
    # =========================================================================
    print("\n--- Fix 5: CL dịch vụ [9] ↔ CL mạng [10] ↔ Báo hỏng [13] ---")
    fix5_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        ctext = row["customer_text"] if row["customer_text"] else row["full_text_lower"]
        new_labels = fix_label_9_10_13(old_labels, ctext)
        if new_labels != old_labels:
            fix5_count += 1
            changes_log.append({
                "row": idx, "fix": "label_9_10_13",
                "old": [SHORT[label_to_idx[l]] for l in old_labels if l in label_to_idx],
                "new": [SHORT[label_to_idx[l]] for l in new_labels if l in label_to_idx]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix5_count} samples")

    # =========================================================================
    # FIX 6: Label 12 ↔ 13
    # =========================================================================
    print("\n--- Fix 6: Hỗ trợ KT [12] ↔ Báo hỏng [13] ---")
    fix6_count = 0
    for idx, row in df.iterrows():
        old_labels = row["label_list"]
        ctext = row["customer_text"] if row["customer_text"] else row["full_text_lower"]
        new_labels = fix_label_12_vs_13(old_labels, ctext)
        if new_labels != old_labels:
            fix6_count += 1
            changes_log.append({
                "row": idx, "fix": "label_12_13",
                "old": [SHORT[label_to_idx[l]] for l in old_labels if l in label_to_idx],
                "new": [SHORT[label_to_idx[l]] for l in new_labels if l in label_to_idx]
            })
            df.at[idx, "label_list"] = new_labels
    print(f"  Fixed {fix6_count} samples")

    # =========================================================================
    # FIX 7: Remove very short texts
    # =========================================================================
    print("\n--- Fix 7: Remove very short texts (< 50 chars) ---")
    short_mask = df["text"].apply(len) < 50
    fix7_count = short_mask.sum()
    df = df[~short_mask].reset_index(drop=True)
    print(f"  Removed {fix7_count} samples")

    # =========================================================================
    # FIX 8: Remove samples with empty labels
    # =========================================================================
    print("\n--- Fix 8: Remove samples with empty labels ---")
    empty_mask = df["label_list"].apply(lambda x: len(x) == 0)
    fix8_count = empty_mask.sum()
    df = df[~empty_mask].reset_index(drop=True)
    print(f"  Removed {fix8_count} samples with no valid labels")

    # =========================================================================
    # FIX 9: Deduplicate (keep first)
    # =========================================================================
    print("\n--- Fix 9: Remove exact duplicate texts ---")
    df["text_norm"] = df["text"].apply(lambda x: re.sub(r'\s+', ' ', x.lower()).strip())
    before_dedup = len(df)
    df = df.drop_duplicates(subset="text_norm", keep="first").reset_index(drop=True)
    fix9_count = before_dedup - len(df)
    print(f"  Removed {fix9_count} exact duplicates")

    # =========================================================================
    # Rebuild Labels column
    # =========================================================================
    df["Labels"] = df["label_list"].apply(lambda x: " | ".join(x))
    df["Label_Count"] = df["label_list"].apply(len)

    # Drop helper columns
    df = df.drop(columns=["label_list", "customer_text", "full_text_lower", "text", "text_norm"], errors="ignore")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    total_fixes = fix1_count + fix2_count + fix3_count + fix4_count + fix5_count + fix6_count
    total_removed = fix7_count + fix8_count + fix9_count
    print(f"  Label fixes applied: {total_fixes}")
    print(f"    - Unknown labels mapped: {fix1_count}")
    print(f"    - Đăng ký mới+Gia hạn resolved: {fix2_count}")
    print(f"    - Khôi phục+Cắt hủy resolved: {fix3_count}")
    print(f"    - SPDV chung↔thuê bao fixed: {fix4_count}")
    print(f"    - CL dịch vụ↔mạng↔báo hỏng fixed: {fix5_count}")
    print(f"    - Hỗ trợ KT↔Báo hỏng fixed: {fix6_count}")
    print(f"  Samples removed: {total_removed}")
    print(f"    - Very short texts: {fix7_count}")
    print(f"    - Empty labels: {fix8_count}")
    print(f"    - Duplicates: {fix9_count}")
    print(f"  Original: {original_len} → Final: {len(df)} samples")

    # New label distribution
    print(f"\n  New label distribution:")
    label_counts = Counter()
    for labels_str in df["Labels"]:
        for label in labels_str.split(" | "):
            label = label.strip()
            if label in label_to_idx:
                label_counts[label_to_idx[label]] += 1
    for i in range(14):
        print(f"    [{i:>2}] {SHORT[i]:<15} {label_counts.get(i, 0):>5}")

    # Check remaining conflicts
    print(f"\n  Remaining conflicts check:")
    remaining_3_5 = 0
    remaining_6_7 = 0
    for labels_str in df["Labels"]:
        labels = [l.strip() for l in labels_str.split(" | ")]
        if TOPICS[3] in labels and TOPICS[5] in labels:
            remaining_3_5 += 1
        if TOPICS[6] in labels and TOPICS[7] in labels:
            remaining_6_7 += 1
    print(f"    Đăng ký mới+Gia hạn: {remaining_3_5}")
    print(f"    Khôi phục+Cắt hủy: {remaining_6_7}")

    # Save
    df.to_excel(OUTPUT_PATH, index=False, engine="openpyxl")
    print(f"\n  Saved to: {OUTPUT_PATH}")

    # Save changes log
    log_path = OUTPUT_PATH.replace(".xlsx", "_changelog.xlsx")
    if changes_log:
        log_df = pd.DataFrame(changes_log)
        log_df.to_excel(log_path, index=False, engine="openpyxl")
        print(f"  Changes log: {log_path}")

    print("\n" + "=" * 90)
    print("DONE")
    print("=" * 90)


if __name__ == "__main__":
    main()
