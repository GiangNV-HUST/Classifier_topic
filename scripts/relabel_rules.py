"""
Rule-based relabeling: ADD missing labels to suspicious conversations.

Identified via annotation quality analysis:
  Rule 1: L3 (Đăng ký mới) missing L5 (Gia hạn) — ~46 conversations
  Rule 2: L1 (SPDV chung) missing L2 (SPDV thuê bao) — ~14 conversations

This script ADDS labels, never removes. Keywords are matched ONLY on
customer text [Khách], NOT on bot/advisor text, to avoid false positives.

Usage:
    python scripts/relabel_rules.py                    # run
    python scripts/relabel_rules.py --dry-run          # preview only
    python scripts/relabel_rules.py --dry-run --verbose # show each change
"""

import argparse
import json
import re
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
# Keyword dictionaries
# ---------------------------------------------------------------------------

# Rule 1: L3 missing L5 — renewal keywords
RENEWAL_KW = [
    "gia hạn", "hết hạn", "hết gói", "hết data", "hết dung lượng",
    "gói đã hết", "gói hết hạn", "duy trì",
]
# Button text to filter out (customer clicking bot menu)
BUTTON_TEXT = "đăng ký và gia hạn gói di động"
# Negative patterns — customer wants to CANCEL renewal, not renew
NEGATIVE_RENEWAL = [
    "huỷ gia hạn", "hủy gia hạn", "tắt gia hạn",
    "bỏ gia hạn", "không gia hạn",
]

# Rule 2: L1 missing L2 — strict subscriber keywords
SUBSCRIBER_KW = [
    "số tôi", "thuê bao tôi", "sim tôi",
    "tài khoản tôi", "tài khoản của tôi",
    "gói của tôi", "gói cước của tôi", "gói tôi đang",
    "tôi đang dùng gói", "tôi đang dùng sim", "tôi đang dùng mạng",
    "sim của em", "số của em", "gói của em",
    "gói đang sử dụng", "dung lượng còn", "ưu đãi còn",
    "đang dùng gói", "kiểm tra gói cước của",
]
# Button/menu text to skip
BUTTON_PATTERNS = [
    "thông tin sản phẩm dịch vụ",
    "hỗ trợ khách hàng",
    "đăng ký và gia hạn",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_customer_lines(chat: str) -> list[str]:
    """Extract individual customer lines from conversation."""
    lines = str(chat).split("\n")
    result = []
    for line in lines:
        line_norm = unicodedata.normalize("NFC", line)
        if line_norm.startswith("[Khách]:"):
            txt = line_norm.split("]:", 1)[1].strip()
            if txt:
                result.append(txt)
    return result


def parse_labels(labels_str: str) -> list[str]:
    """Parse pipe-separated labels into a list."""
    if pd.isna(labels_str) or not labels_str:
        return []
    return [label.strip() for label in str(labels_str).split(" | ") if label.strip()]


def join_labels(label_list: list[str]) -> str:
    """Join labels back to pipe-separated string."""
    return " | ".join(label_list)


def label_names(label_list: list[str]) -> list[str]:
    """Convert full topic names to short names for display."""
    topic_to_short = {t: s for t, s in zip(TOPICS, SHORT)}
    return [topic_to_short.get(l, l[:20]) for l in label_list]


# ---------------------------------------------------------------------------
# Rule functions
# ---------------------------------------------------------------------------

def check_rule_add_l5(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """Rule 1: L3 (Đăng ký mới) without L5 (Gia hạn).

    If customer says renewal keywords (excluding button clicks and negative
    patterns), ADD L5 to labels.
    """
    if TOPICS[3] not in label_list or TOPICS[5] in label_list:
        return False, "", ""

    # Build non-button customer text
    non_button_lines = []
    for line in kh_lines:
        if BUTTON_TEXT not in line.lower():
            non_button_lines.append(line.lower())
    non_button_text = " ".join(non_button_lines)

    if not non_button_text:
        return False, "", ""

    # Check negative patterns first
    if any(neg in non_button_text for neg in NEGATIVE_RENEWAL):
        return False, "", ""

    # Check renewal keywords
    for kw in RENEWAL_KW:
        if kw in non_button_text:
            return True, TOPICS[5], f"KH nói \"{kw}\" → ADD L5 (Gia hạn)"

    return False, "", ""


def check_rule_add_l2(label_list: list[str], kh_lines: list[str]) -> tuple[bool, str, str]:
    """Rule 2: L1 (SPDV chung) without L2 (SPDV thuê bao).

    If customer uses subscriber-specific keywords (excluding button clicks
    and competitor mentions), ADD L2 to labels.
    """
    if TOPICS[1] not in label_list or TOPICS[2] in label_list:
        return False, "", ""

    for line in kh_lines:
        ll = line.lower()

        # Skip button/menu lines
        if any(bp in ll for bp in BUTTON_PATTERNS):
            continue

        # Skip competitor mentions
        if "fpt" in ll:
            continue

        for kw in SUBSCRIBER_KW:
            if kw in ll:
                return True, TOPICS[2], f"KH nói \"{kw}\" → ADD L2 (SPDV thuê bao)"

    return False, "", ""


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def apply_all_rules(label_list: list[str], kh_lines: list[str]) -> tuple[list[str], list[dict]]:
    """Apply all rules to one row. Returns (new_labels, list_of_changes)."""
    result = list(label_list)
    changes = []

    for rule_name, check_fn in [("add_l5", check_rule_add_l5), ("add_l2", check_rule_add_l2)]:
        should_add, label_to_add, reason = check_fn(result, kh_lines)
        if should_add and label_to_add not in result:
            result.append(label_to_add)
            changes.append({
                "rule": rule_name,
                "added_label": label_to_add,
                "reason": reason,
            })

    return result, changes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Rule-based relabeling: ADD missing labels")
    parser.add_argument("--input", type=str,
                        default=str(BASE_DIR / "data" / "DataClean_Combined_FINAL.xlsx"),
                        help="Input Excel file")
    parser.add_argument("--output", type=str,
                        default=str(BASE_DIR / "data" / "DataClean_Combined_FINAL_relabeled.xlsx"),
                        help="Output Excel file")
    parser.add_argument("--log", type=str,
                        default=str(BASE_DIR / "data" / "relabel_rules_log.json"),
                        help="Change log JSON file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without saving")
    parser.add_argument("--verbose", action="store_true",
                        help="Print each change")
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
    modified_count = 0
    rule_counts = {"add_l5": 0, "add_l2": 0}

    for idx, row in df.iterrows():
        label_list = parse_labels(row["Labels"])
        kh_lines = extract_customer_lines(row["Chat History"])

        new_labels, changes = apply_all_rules(label_list, kh_lines)

        if changes:
            modified_count += 1

            # Get customer text snippet
            kh_snippet = " ".join(kh_lines)[:200]

            for change in changes:
                rule_counts[change["rule"]] += 1
                log_entry = {
                    "row_idx": int(idx),
                    "rule": change["rule"],
                    "old_labels": label_names(label_list),
                    "new_labels": label_names(new_labels),
                    "added_label": change["added_label"],
                    "reason": change["reason"],
                    "customer_text_snippet": kh_snippet,
                }
                change_log.append(log_entry)

                if args.verbose:
                    short_old = label_names(label_list)
                    short_new = label_names(new_labels)
                    print(f"  Row {idx}: {short_old} → {short_new}")
                    print(f"    {change['reason']}")
                    print(f"    KH: {kh_snippet[:150]}")
                    print()

            # Update dataframe
            if not args.dry_run:
                df.at[idx, "Labels"] = join_labels(new_labels)
                df.at[idx, "Label_Count"] = len(new_labels)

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
        print("RELABELING COMPLETE")
    print("=" * 60)
    print(f"  Rule add_l5 (L3→+L5): {rule_counts['add_l5']} rows")
    print(f"  Rule add_l2 (L1→+L2): {rule_counts['add_l2']} rows")
    print(f"  Total modified: {modified_count} rows")
    print()

    if not args.dry_run and after_counts:
        print("Label distribution changes:")
        for short in SHORT:
            before = before_counts.get(short, 0)
            after = after_counts.get(short, 0)
            diff = after - before
            if diff != 0:
                print(f"  {short}: {before} → {after} (+{diff})")
        print()

    # Save outputs
    if not args.dry_run:
        df.to_excel(args.output, index=False)
        print(f"Saved: {args.output}")

    with open(args.log, "w", encoding="utf-8") as f:
        json.dump(change_log, f, ensure_ascii=False, indent=2)
    print(f"Log: {args.log} ({len(change_log)} entries)")


if __name__ == "__main__":
    main()
