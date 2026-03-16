"""
Data Cleaning + Relabeling v2: Comprehensive data quality improvement.

Based on deep analysis of annotation quality:
  Noise removal: N1 (empty text), N2 (button-click only), N3 (ultra-short)
  Relabeling: R1-R6 (missing co-labels, wrong labels)

Keywords matched ONLY on customer text [Khách], NOT on bot/advisor.

Usage:
    python scripts/relabel_v2.py --dry-run --verbose   # preview all
    python scripts/relabel_v2.py --dry-run --skip-noise # only relabel preview
    python scripts/relabel_v2.py                        # run for real
"""

import argparse
import json
import sys
import io
import unicodedata
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

TOPICS = [
    "Khách hàng tra cứu thông tin thẻ cào",                                                # 0
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",                                 # 1
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",                # 2
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",                                 # 3
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",  # 4
    "Khách hàng có nhu cầu gia hạn",                                                        # 5
    "Khách hàng có nhu cầu khôi phục dịch vụ",                                              # 6
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",                                     # 7
    "Khách hàng phản ánh về chất lượng phục vụ",                                             # 8
    "Khách hàng phản ánh về chất lượng dịch vụ",                                             # 9
    "Khách hàng phản ánh về chất lượng mạng",                                                # 10
    "Khách hàng phản ánh về cước",                                                           # 11
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",                                                   # 12
    "Khách hàng báo hỏng dịch vụ",                                                           # 13
]

SHORT = [
    "Thẻ cào", "SPDV chung", "SPDV thuê bao", "Đăng ký mới",
    "Thay đổi TT", "Gia hạn", "Khôi phục", "Cắt hủy",
    "CL phục vụ", "CL dịch vụ", "CL mạng", "Cước",
    "Hỗ trợ KT", "Báo hỏng",
]

# ---------------------------------------------------------------------------
# Button patterns (bot menu options customers click)
# ---------------------------------------------------------------------------
BUTTON_PATTERNS = [
    "đăng ký và gia hạn",
    "thông tin sản phẩm dịch vụ",
    "hỗ trợ khách hàng",
    "dịch vụ di động",
    "dịch vụ cố định",
    "tra cứu thông tin thuê bao",
    "khiếu nại phản ánh",
    "báo hỏng dịch vụ",
    "dịch vụ cntt",
    "hỗ trợ kỹ thuật",
    "thông tin gói cước",
    "thanh toán cước",
    "submit_survey_system",
    "đăng ký gói cước",
    "gia hạn gói cước",
    "thay đổi gói cước",
    "cắt hủy dịch vụ",
    "khôi phục dịch vụ",
    "tạm dừng dịch vụ",
    "phản ánh dv di động",
    "phản ánh dv cố định",
    "phản ánh khác",
    "dịch vụ cuộc gọi và tin nhắn",
    "dịch vụ data",
    "dịch vụ sms",
    "tết sum vầy",
]

# ---------------------------------------------------------------------------
# Keyword dictionaries for relabel rules
# ---------------------------------------------------------------------------

# R1: L3-only missing L1 — customer asks about product info
PRODUCT_INFO_KW = [
    "tư vấn", "có gói nào", "giá bao nhiêu", "bao nhiêu tiền",
    "giá cước", "danh sách gói", "gói nào rẻ", "gói nào phù hợp",
    "gói nào tốt", "có những gói", "các gói", "so sánh gói",
]

# R2: L1 missing L2 — customer asks about their subscription
SUBSCRIBER_KW = [
    "của tôi", "số tôi", "thuê bao tôi", "sim tôi",
    "tài khoản tôi", "tài khoản của tôi",
    "gói của tôi", "gói cước của tôi", "gói tôi đang",
    "tôi đang dùng gói", "tôi đang dùng sim", "tôi đang dùng mạng",
    "sim của em", "số của em", "gói của em",
    "gói đang sử dụng", "dung lượng còn", "ưu đãi còn",
    "đang dùng gói", "kiểm tra gói cước của",
]

# R3: L2 missing L1 — customer also asks general questions
GENERAL_QUERY_KW = [
    "có gói nào", "giá bao nhiêu", "gói nào rẻ", "danh sách gói",
    "tư vấn gói", "có những gói", "gói nào phù hợp", "các gói cước",
    "bao nhiêu tiền", "giá cước",
]

# R4: L9 missing L10 — mobile/network keywords
MOBILE_KW = [
    "sóng yếu", "mất sóng", "không có sóng", "phủ sóng",
    "4g chậm", "4g yếu", "3g chậm", "3g yếu", "5g",
    "di động", "không gọi được", "không nhắn tin được",
    "không gửi tin nhắn", "không nhận tin nhắn",
    "không nghe được", "mất sóng di động",
]
# Exclusion: fixed-line context → L9 is correct
FIXED_LINE_CONTEXT = [
    "internet", "wifi", "mytv", "truyền hình", "cáp quang",
    "fiber", "modem", "brcđ", "ftth", "mega", "home",
    "đường truyền", "router", "ont",
]

# R5: L8 missing L9 — service quality complaint alongside staff complaint
SERVICE_QUALITY_KW = [
    "chậm", "lag", "giật", "lỗi", "không ổn định",
    "tốc độ", "chất lượng kém", "không vào được",
    "không truy cập", "không sử dụng được", "yếu",
    "nhòe", "mất kênh", "không xem được",
]
STAFF_KW = [
    "nhân viên", "tổng đài viên", "kỹ thuật viên", "giao dịch viên",
    "thái độ", "ngắt cuộc gọi", "không lịch sự", "phục vụ kém",
    "chờ lâu", "đợi lâu",
]

# R6: L8 without any complaint keyword
COMPLAINT_KW = [
    "phản ánh", "khiếu nại", "thái độ", "nhân viên", "tổng đài",
    "chờ lâu", "đợi lâu", "không hài lòng", "kém", "phục vụ",
    "ngắt cuộc gọi", "kỹ thuật viên", "giao dịch viên",
    "không tôn trọng", "bực", "tệ", "chán", "nóng giận",
    "hỗ trợ chậm", "không giải quyết", "không xử lý",
    "lần nào cũng", "mấy lần rồi", "nhiều lần",
    "vô ích", "vô trách nhiệm", "bất lực", "bất lịch sự",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_customer_lines(chat: str) -> list[str]:
    """Extract customer lines from conversation."""
    lines = str(chat).split("\n")
    result = []
    for line in lines:
        line_norm = unicodedata.normalize("NFC", line)
        if line_norm.startswith("[Khách]:"):
            txt = line_norm.split("]:", 1)[1].strip()
            if txt:
                result.append(txt)
    return result


def is_button_click(line: str) -> bool:
    """Check if a customer line is just a bot menu button click."""
    ll = line.lower().strip()
    if len(ll.split()) > 10:
        return False
    return any(bp in ll for bp in BUTTON_PATTERNS)


def get_real_customer_lines(kh_lines: list[str]) -> list[str]:
    """Filter out button clicks, return real customer text."""
    return [line for line in kh_lines if not is_button_click(line)]


def get_customer_word_count(kh_lines: list[str]) -> int:
    """Count words in real (non-button) customer text."""
    real_lines = get_real_customer_lines(kh_lines)
    return sum(len(line.split()) for line in real_lines)


def parse_labels(labels_str: str) -> list[str]:
    """Parse pipe-separated labels into a list."""
    if pd.isna(labels_str) or not labels_str:
        return []
    return [label.strip() for label in str(labels_str).split(" | ") if label.strip()]


def join_labels(label_list: list[str]) -> str:
    """Join labels back to pipe-separated string."""
    return " | ".join(label_list)


def label_names(label_list: list[str]) -> list[str]:
    """Convert full topic names to short names."""
    topic_to_short = {t: s for t, s in zip(TOPICS, SHORT)}
    return [topic_to_short.get(l, l[:20]) for l in label_list]


# ---------------------------------------------------------------------------
# Noise removal rules
# ---------------------------------------------------------------------------

def check_noise_n1(kh_lines: list[str]) -> tuple[bool, str]:
    """N1: No customer text at all."""
    if len(kh_lines) == 0:
        return True, "N1: Customer text rỗng (0 lines)"
    # All lines empty after strip
    if all(not line.strip() for line in kh_lines):
        return True, "N1: Customer text rỗng (all empty lines)"
    return False, ""


def check_noise_n2(kh_lines: list[str]) -> tuple[bool, str]:
    """N2: All customer lines are button clicks."""
    if not kh_lines:
        return False, ""  # Handled by N1
    real_lines = get_real_customer_lines(kh_lines)
    if len(real_lines) == 0:
        return True, "N2: Tất cả customer text là button clicks"
    return False, ""


def check_noise_n3(kh_lines: list[str]) -> tuple[bool, str]:
    """N3: Customer text too short (<5 real words)."""
    word_count = get_customer_word_count(kh_lines)
    if word_count < 5:
        return True, f"N3: Customer text cực ngắn ({word_count} words)"
    return False, ""


# ---------------------------------------------------------------------------
# Relabel rules
# ---------------------------------------------------------------------------

def check_rule_r1(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R1: L3 (Đăng ký) alone missing L1 (SPDV chung).
    Customer asks about product info while wanting to register.
    """
    if TOPICS[3] not in label_list:
        return False, "", ""
    if TOPICS[1] in label_list or TOPICS[2] in label_list:
        return False, "", ""

    real_lines = get_real_customer_lines(kh_lines)
    text = " ".join(line.lower() for line in real_lines)

    for kw in PRODUCT_INFO_KW:
        if kw in text:
            return True, TOPICS[1], f"R1: KH nói \"{kw}\" → ADD L1 (SPDV chung)"

    return False, "", ""


def check_rule_r2(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R2: L1 (SPDV chung) missing L2 — customer asks about their subscription."""
    if TOPICS[1] not in label_list or TOPICS[2] in label_list:
        return False, "", ""

    for line in kh_lines:
        ll = line.lower()
        if is_button_click(line):
            continue
        if "fpt" in ll:
            continue
        for kw in SUBSCRIBER_KW:
            if kw in ll:
                return True, TOPICS[2], f"R2: KH nói \"{kw}\" → ADD L2 (SPDV thuê bao)"

    return False, "", ""


def check_rule_r3(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R3: L2 (SPDV thuê bao) missing L1 — customer also asks general questions."""
    if TOPICS[2] not in label_list or TOPICS[1] in label_list:
        return False, "", ""

    real_lines = get_real_customer_lines(kh_lines)
    text = " ".join(line.lower() for line in real_lines)

    for kw in GENERAL_QUERY_KW:
        if kw in text:
            return True, TOPICS[1], f"R3: KH nói \"{kw}\" → ADD L1 (SPDV chung)"

    return False, "", ""


def check_rule_r4(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R4: L9 (CL dịch vụ CỐ ĐỊNH) has mobile keywords → ADD L10.
    Only if conversation is truly about mobile, not fixed-line.
    """
    if TOPICS[9] not in label_list or TOPICS[10] in label_list:
        return False, "", ""

    real_lines = get_real_customer_lines(kh_lines)
    text = " ".join(line.lower() for line in real_lines)

    if not text:
        return False, "", ""

    # Check if context is fixed-line → L9 is correct, skip
    has_fixed = any(ctx in text for ctx in FIXED_LINE_CONTEXT)

    # Check mobile keywords
    for kw in MOBILE_KW:
        if kw in text:
            if has_fixed:
                # Mixed context — skip to avoid false positive
                continue
            return True, TOPICS[10], f"R4: KH nói \"{kw}\" (mobile) → ADD L10 (CL mạng)"

    return False, "", ""


def check_rule_r5(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R5: L8 (CL phục vụ) missing L9 — customer also complains about service quality."""
    if TOPICS[8] not in label_list or TOPICS[9] in label_list:
        return False, "", ""

    real_lines = get_real_customer_lines(kh_lines)
    text = " ".join(line.lower() for line in real_lines)

    # Must have BOTH staff complaint AND service quality issue
    has_staff = any(kw in text for kw in STAFF_KW)
    has_service = any(kw in text for kw in SERVICE_QUALITY_KW)

    if has_staff and has_service:
        for kw in SERVICE_QUALITY_KW:
            if kw in text:
                return True, TOPICS[9], f"R5: KH phản ánh cả staff + dịch vụ \"{kw}\" → ADD L9"

    return False, "", ""


def check_rule_r6(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """R6: L8 without any complaint keyword → REMOVE L8."""
    if TOPICS[8] not in label_list:
        return False, "", ""

    real_lines = get_real_customer_lines(kh_lines)
    text = " ".join(line.lower() for line in real_lines)

    if not text:
        return False, "", ""  # Empty text handled by noise rules

    has_complaint = any(kw in text for kw in COMPLAINT_KW)
    if not has_complaint:
        return True, TOPICS[8], "R6: L8 không có complaint keyword → REMOVE L8"

    return False, "", ""


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def apply_all(label_list: list[str], kh_lines: list[str], skip_noise: bool = False):
    """Apply all rules to one row.

    Returns:
        action: "keep" | "remove_row" | "modify"
        new_labels: updated label list
        changes: list of change dicts
    """
    changes = []
    result = list(label_list)

    # --- Noise removal ---
    if not skip_noise:
        for rule_name, check_fn in [("N1", check_noise_n1), ("N2", check_noise_n2), ("N3", check_noise_n3)]:
            should_remove, reason = check_fn(kh_lines)
            if should_remove:
                changes.append({"rule": rule_name, "action": "remove_row", "reason": reason})
                return "remove_row", result, changes

    # --- Relabel: ADD missing co-labels ---
    for rule_name, check_fn in [
        ("R1", check_rule_r1),
        ("R2", check_rule_r2),
        ("R3", check_rule_r3),
        ("R4", check_rule_r4),
        ("R5", check_rule_r5),
    ]:
        should_change, label_to_add, reason = check_fn(result, kh_lines)
        if should_change and label_to_add not in result:
            result.append(label_to_add)
            changes.append({"rule": rule_name, "action": "add_label", "label": label_to_add, "reason": reason})

    # --- Relabel: REMOVE wrong labels ---
    should_remove_l8, label_to_remove, reason = check_rule_r6(result, kh_lines)
    if should_remove_l8:
        result = [l for l in result if l != label_to_remove]
        if len(result) == 0:
            changes.append({"rule": "R6", "action": "remove_row", "reason": reason + " (L8 là label duy nhất)"})
            return "remove_row", result, changes
        else:
            changes.append({"rule": "R6", "action": "remove_label", "label": label_to_remove, "reason": reason})

    if changes and any(c["action"] != "remove_row" for c in changes):
        return "modify", result, changes

    return "keep", result, changes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Data Cleaning + Relabeling v2")
    parser.add_argument("--input", type=str,
                        default=str(BASE_DIR / "data" / "DataClean_Combined_FINAL_relabeled.xlsx"))
    parser.add_argument("--output", type=str,
                        default=str(BASE_DIR / "data" / "DataClean_Combined_v2.xlsx"))
    parser.add_argument("--log", type=str,
                        default=str(BASE_DIR / "data" / "relabel_v2_log.json"))
    parser.add_argument("--dry-run", action="store_true", help="Preview without saving")
    parser.add_argument("--verbose", action="store_true", help="Print each change")
    parser.add_argument("--skip-noise", action="store_true", help="Skip noise removal, only relabel")
    args = parser.parse_args()

    print(f"Loading: {args.input}")
    df = pd.read_excel(args.input)
    print(f"Loaded {len(df)} rows")

    # Count labels before
    before_counts = {}
    for i, short in enumerate(SHORT):
        count = sum(1 for _, row in df.iterrows() if TOPICS[i] in str(row["Labels"]))
        before_counts[short] = count

    # Process each row
    change_log = []
    rows_to_remove = set()
    modified_count = 0
    rule_counts = {}

    for idx, row in df.iterrows():
        label_list = parse_labels(row["Labels"])
        kh_lines = extract_customer_lines(row["Chat History"])

        action, new_labels, changes = apply_all(label_list, kh_lines, skip_noise=args.skip_noise)

        if not changes:
            continue

        kh_snippet = " ".join(get_real_customer_lines(kh_lines))[:200]

        for change in changes:
            rule = change["rule"]
            rule_counts[rule] = rule_counts.get(rule, 0) + 1

            log_entry = {
                "row_idx": int(idx),
                "rule": rule,
                "action": change["action"],
                "old_labels": label_names(label_list),
                "new_labels": label_names(new_labels) if action != "remove_row" else [],
                "reason": change["reason"],
                "customer_text_snippet": kh_snippet,
            }
            change_log.append(log_entry)

            if args.verbose:
                short_old = label_names(label_list)
                short_new = label_names(new_labels) if action != "remove_row" else "REMOVED"
                print(f"  Row {idx}: {short_old} → {short_new}")
                print(f"    {change['reason']}")
                if kh_snippet:
                    print(f"    KH: {kh_snippet[:150]}")
                print()

        if action == "remove_row":
            rows_to_remove.add(idx)
        elif action == "modify":
            modified_count += 1
            if not args.dry_run:
                df.at[idx, "Labels"] = join_labels(new_labels)
                df.at[idx, "Label_Count"] = len(new_labels)

    # Remove noise rows
    if not args.dry_run and rows_to_remove:
        df = df.drop(index=list(rows_to_remove)).reset_index(drop=True)

    # Count labels after
    after_counts = {}
    if not args.dry_run:
        for i, short in enumerate(SHORT):
            count = sum(1 for _, row in df.iterrows() if TOPICS[i] in str(row["Labels"]))
            after_counts[short] = count

    # Print summary
    print()
    print("=" * 60)
    if args.dry_run:
        print("DRY RUN - No changes saved")
    else:
        print("RELABELING v2 COMPLETE")
    print("=" * 60)

    print("\nNoise removal:")
    for rule in ["N1", "N2", "N3"]:
        count = rule_counts.get(rule, 0)
        print(f"  {rule}: {count} rows")
    print(f"  Total rows to remove: {len(rows_to_remove)}")

    print("\nRelabeling:")
    for rule in ["R1", "R2", "R3", "R4", "R5", "R6"]:
        count = rule_counts.get(rule, 0)
        print(f"  {rule}: {count} rows")
    print(f"  Total modified: {modified_count}")

    print(f"\nData size: {len(df) + len(rows_to_remove)} → {len(df) + len(rows_to_remove) - len(rows_to_remove)} rows")
    if not args.dry_run:
        print(f"Data size after: {len(df)} rows")

    if not args.dry_run and after_counts:
        print("\nLabel distribution changes:")
        for short in SHORT:
            before = before_counts.get(short, 0)
            after = after_counts.get(short, 0)
            diff = after - before
            if diff != 0:
                sign = "+" if diff > 0 else ""
                print(f"  {short}: {before} → {after} ({sign}{diff})")

    # Save
    if not args.dry_run:
        df.to_excel(args.output, index=False)
        print(f"\nSaved: {args.output}")

    with open(args.log, "w", encoding="utf-8") as f:
        json.dump(change_log, f, ensure_ascii=False, indent=2)
    print(f"Log: {args.log} ({len(change_log)} entries)")


if __name__ == "__main__":
    main()
