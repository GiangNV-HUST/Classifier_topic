"""
Relabel ambiguous samples using GPT-4o.

For each sample that has co-occurring ambiguous label pairs,
GPT-4o reads the conversation and applies disambiguation rules
to correct the labels.

Usage:
    python scripts/relabel_ambiguous.py
    python scripts/relabel_ambiguous.py --dry-run          # Preview without calling API
    python scripts/relabel_ambiguous.py --max-samples 10   # Test with 10 samples first
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_env

load_env()

# ============================================================================
# 22 LABELS (original system)
# ============================================================================
ALL_LABELS = [
    "Khách hàng tra cứu thông tin thẻ cào",
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",
    "Khách hàng muốn tra cứu chương trình Vinaphone Plus",
    "Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng",
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",
    "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
    "Khách hàng có nhu cầu gia hạn",
    "Khách hàng có nhu cầu tạm dừng",
    "Khách hàng có nhu cầu khôi phục dịch vụ",
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
    "Khách hàng phản ánh về chất lượng phục vụ",
    "Khách hàng phản ánh về chất lượng dịch vụ",
    "Khách hàng phản ánh về chất lượng mạng",
    "Khách hàng phản ánh về cước",
    "Khách hàng phản ánh về hóa đơn",
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",
    "Khách hàng báo hỏng dịch vụ",
    "Khách hàng phản ánh về ví VNPT Money",
    "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế",
    "Không phân loại được",
]

# ============================================================================
# 12 AMBIGUOUS PAIRS + DISAMBIGUATION RULES
# ============================================================================
AMBIGUOUS_PAIRS = [
    {
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": (
            "Label A (CL dịch vụ): dịch vụ VẪN HOẠT ĐỘNG nhưng KHÔNG ĐẠT CHẤT LƯỢNG "
            "(chậm, yếu, không ổn định, nhòe hình). "
            "Label B (Báo hỏng): dịch vụ MẤT HOÀN TOÀN hoặc THIẾT BỊ HƯ HỎNG "
            "(mất kết nối hoàn toàn, modem không lên đèn, đứt cáp). "
            "Nếu KH vừa mô tả chất lượng kém vừa báo mất dịch vụ → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng phản ánh về chất lượng mạng",
        "rule": (
            "Label A (CL dịch vụ): vấn đề CHẤT LƯỢNG KHI ĐÃ CÓ SÓNG "
            "(gọi không nghe rõ, tin nhắn không gửi được, dữ liệu chậm dù có sóng). "
            "Label B (CL mạng): vấn đề PHỦ SÓNG theo KHU VỰC ĐỊA LÝ "
            "(nhắc đến địa điểm cụ thể, 'ở đây không có sóng', 'vào hầm mất sóng'). "
            "Nếu vừa có vấn đề sóng vừa chất lượng kém → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",
        "rule": (
            "Label A (SPDV chung): hỏi thông tin CHUNG, KHÔNG có từ 'của tôi'. "
            "Hỏi tên gói, giá gói, ưu đãi của gói, chưa đề cập thuê bao cụ thể. "
            "Label B (SPDV thuê bao): hỏi thông tin GẮN VỚI THUÊ BAO CỤ THỂ. "
            "Có 'của tôi', 'số tôi đang dùng', 'tài khoản tôi', hỏi còn bao nhiêu ưu đãi, ngày hết hạn."
        ),
    },
    {
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": (
            "Label A (SPDV chung): KH chỉ muốn BIẾT THÔNG TIN, chưa có ý định mua. "
            "Label B (Đăng ký mới): KH có ý định MUA/ĐĂNG KÝ rõ ràng "
            "('đăng ký được không?', 'cho tôi lắp', 'tôi muốn dùng gói này', 'thủ tục như thế nào'). "
            "Nếu KH vừa hỏi thông tin vừa có ý định đăng ký → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng có nhu cầu gia hạn",
        "rule": (
            "Label A (Đăng ký mới): đăng ký LẦN ĐẦU, dịch vụ CHƯA TỪNG CÓ. "
            "Không đề cập gói cũ, không nhắc 'hết hạn', hỏi thủ tục lắp đặt. "
            "Label B (Gia hạn): gói đã TỒN TẠI hoặc HẾT HẠN, muốn DUY TRÌ TIẾP. "
            "Có 'hết hạn rồi', 'gia hạn thêm', 'tái tục', nhắc tên gói đang dùng. "
            "LƯU Ý: KH dùng từ 'đăng ký' nhưng gói đã tồn tại/hết hạn → Label B (Gia hạn)."
        ),
    },
    {
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
        "rule": (
            "Label A (Đăng ký mới): KH CHƯA CÓ dịch vụ, muốn MUA MỚI. "
            "Có 'muốn lắp', 'đăng ký lần đầu', 'nhà tôi chưa có Internet'. "
            "Label B (Thay đổi gói): KH ĐANG CÓ dịch vụ, muốn THAY THẾ/NÂNG/HẠ. "
            "Có 'đổi sang', 'nâng lên', 'hạ xuống', 'gói đang dùng', 'gói hiện tại'."
        ),
    },
    {
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng phản ánh về hóa đơn",
        "rule": (
            "Label A (Cước): phản ánh số tiền bị TRỪ SAI hoặc TÍNH SAI. "
            "Có 'bị trừ tiền không rõ', 'cước cao bất thường', 'đã nạp tiền mà vẫn bị khóa'. "
            "Label B (Hóa đơn): phản ánh THÔNG TIN TRÊN HÓA ĐƠN sai hoặc yêu cầu xuất/in hóa đơn VAT. "
            "Có 'in hóa đơn', 'xuất VAT', 'hóa đơn điện tử', 'tên công ty trên hóa đơn sai'."
        ),
    },
    {
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng có nhu cầu khôi phục dịch vụ",
        "rule": (
            "Label A (Cước): KH CHỈ PHẢN ÁNH tiền sai / bị trừ không rõ. "
            "Label B (Khôi phục): KH CHỈ MUỐN MỞ KHÓA dịch vụ (không đề cập cước sai). "
            "Nếu KH vừa PHẢN ÁNH CƯỚC vừa YÊU CẦU MỞ KHÓA → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng yêu cầu hỗ trợ kỹ thuật",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": (
            "Label A (Hỗ trợ KT): KH YÊU CẦU HƯỚNG DẪN hoặc HỖ TRỢ THỰC HIỆN. "
            "Có hỏi cách làm, nhờ hướng dẫn, cấu hình lại, đổi mật khẩu. "
            "Label B (Báo hỏng): KH CHỈ THÔNG BÁO sự cố, yêu cầu cử kỹ thuật viên. "
            "Mô tả triệu chứng hỏng hóc. "
            "Nếu KH báo hỏng VÀ nhờ hỗ trợ kỹ thuật → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng có nhu cầu tạm dừng",
        "label_b": "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
        "rule": (
            "Label A (Tạm dừng): TẠM THỜI, CÓ Ý ĐỊNH QUAY LẠI. "
            "Có 'tạm', 'một thời gian', 'khi nào về sẽ mở lại', nêu mốc thời gian cụ thể. "
            "Label B (Cắt hủy): VĨNH VIỄN, KHÔNG TIẾP TỤC. "
            "Có 'hủy hẳn', 'không dùng nữa', 'thanh lý', 'chấm dứt hợp đồng'."
        ),
    },
    {
        "label_a": "Khách hàng muốn tra cứu chương trình Vinaphone Plus",
        "label_b": "Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng",
        "rule": (
            "Label A (Vinaphone Plus): CHỈ HỎI thông tin điểm, chương trình. "
            "Có 'điểm của tôi là bao nhiêu?', 'có chương trình gì?', không đề cập đổi. "
            "Label B (Đổi điểm): có hành động CỤ THỂ MUỐN ĐỔI. "
            "Có 'cho tôi đổi', 'tôi muốn dùng điểm để lấy', 'thủ tục đổi điểm'. "
            "Nếu hỏi điểm VÀ muốn đổi trong cùng cuộc gọi → gán cả hai."
        ),
    },
    {
        "label_a": "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": (
            "Label A (CVQT): ưu tiên TUYỆT ĐỐI khi có bất kỳ dấu hiệu nào: "
            "'roaming', 'đi nước ngoài', 'ra nước ngoài', 'chuyển vùng', tên quốc gia, "
            "'dùng ở nước ngoài', 'gói quốc tế'. "
            "Label B (Đăng ký mới): chỉ dùng khi KHÔNG có context nào về nước ngoài. "
            "Nếu có context nước ngoài + đăng ký gói → chỉ gán Label A (CVQT), bỏ Label B."
        ),
    },
]

# ============================================================================
# SYSTEM PROMPT
# ============================================================================
SYSTEM_PROMPT = """Bạn là chuyên gia gán nhãn dữ liệu dịch vụ khách hàng VNPT.

NHIỆM VỤ: Đọc cuộc hội thoại và quyết định nhãn nào ĐÚNG cho cuộc hội thoại, dựa trên các quy tắc phân biệt được cung cấp.

QUAN TRỌNG:
- Giữ nguyên tất cả nhãn KHÔNG liên quan đến cặp nhập nhằng
- Chỉ sửa/xóa/thêm nhãn trong cặp nhập nhằng đang xét
- Một cuộc hội thoại có thể có NHIỀU nhãn (multi-label)
- Trả lời CHÍNH XÁC theo format JSON yêu cầu
- KHÔNG giải thích, KHÔNG thêm text ngoài JSON"""


def build_user_prompt(conversation, current_labels, pair):
    """Build prompt for a single sample."""
    return f"""Cuộc hội thoại:
\"\"\"
{conversation[:3000]}
\"\"\"

Nhãn hiện tại: {json.dumps(current_labels, ensure_ascii=False)}

CẶP NHÃN NHẬP NHẰNG cần xem xét:
- Label A: {pair['label_a']}
- Label B: {pair['label_b']}

QUY TẮC PHÂN BIỆT:
{pair['rule']}

Dựa trên quy tắc trên, hãy quyết định:
1. Giữ Label A, bỏ Label B
2. Giữ Label B, bỏ Label A
3. Giữ cả hai (nếu cuộc hội thoại thỏa mãn cả hai điều kiện)

Trả lời CHÍNH XÁC format JSON:
{{"labels": ["nhãn 1", "nhãn 2", ...], "reason": "lý do ngắn gọn"}}

Trong đó "labels" là TOÀN BỘ danh sách nhãn đúng cho cuộc hội thoại này (bao gồm cả nhãn không liên quan đến cặp nhập nhằng)."""


def relabel_sample(client, conversation, current_labels, pair, model="gpt-4o"):
    """Call GPT-4o to relabel a single sample."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(conversation, current_labels, pair)},
        ],
        temperature=0.0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Preview without API calls")
    parser.add_argument("--max-samples", type=int, default=0, help="Max samples to process (0=all)")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model name")
    parser.add_argument("--output", type=str, default="data/DataClean_Combined_grouped_relabeled.xlsx")
    parser.add_argument("--log", type=str, default="data/relabel_log.json")
    args = parser.parse_args()

    # Load data
    print("Loading data...")
    df = pd.read_excel("data/DataClean_Combined_grouped.xlsx")

    def parse_labels(labels_str):
        if pd.isna(labels_str):
            return []
        return [l.strip() for l in labels_str.split(" | ")]

    df["label_list"] = df["Labels"].apply(parse_labels)
    df["label_set"] = df["label_list"].apply(set)

    # Find ambiguous samples
    print("Finding ambiguous samples...")
    ambiguous = []  # (row_index, pair_index, pair_info)
    for pair_idx, pair in enumerate(AMBIGUOUS_PAIRS):
        la, lb = pair["label_a"], pair["label_b"]
        for row_idx in range(len(df)):
            ls = df.at[row_idx, "label_set"]
            if la in ls and lb in ls:
                ambiguous.append((row_idx, pair_idx, pair))

    # Deduplicate by row (keep first pair encountered)
    seen_rows = {}
    for row_idx, pair_idx, pair in ambiguous:
        if row_idx not in seen_rows:
            seen_rows[row_idx] = []
        seen_rows[row_idx].append((pair_idx, pair))

    total = len(seen_rows)
    print(f"Found {total} ambiguous samples across {len(ambiguous)} pair occurrences")

    if args.max_samples > 0:
        # Limit
        row_indices = list(seen_rows.keys())[:args.max_samples]
        seen_rows = {k: seen_rows[k] for k in row_indices}
        print(f"Limited to {len(seen_rows)} samples")

    if args.dry_run:
        print("\n=== DRY RUN - No API calls ===")
        for i, (row_idx, pairs) in enumerate(list(seen_rows.items())[:5]):
            labels = df.at[row_idx, "label_list"]
            conv = df.at[row_idx, "Chat History"][:200]
            pair_names = [f"P{p[0]+1}" for p in pairs]
            print(f"\n  Sample {i+1} (row {row_idx}):")
            print(f"  Labels: {labels}")
            print(f"  Pairs: {pair_names}")
            print(f"  Conv: {conv}...")
        print(f"\n  ... and {len(seen_rows)-5} more")
        return

    # Initialize OpenAI
    client = OpenAI()
    print(f"Using model: {args.model}")

    # Process
    changes_log = []
    changed_count = 0
    error_count = 0

    for i, (row_idx, pairs) in enumerate(seen_rows.items()):
        conversation = df.at[row_idx, "Chat History"]
        current_labels = df.at[row_idx, "label_list"]

        # Process each ambiguous pair for this sample
        working_labels = list(current_labels)

        for pair_idx, pair in pairs:
            la, lb = pair["label_a"], pair["label_b"]
            # Only process if both labels still present
            if la in working_labels and lb in working_labels:
                try:
                    result = relabel_sample(
                        client, conversation, working_labels, pair, args.model
                    )
                    new_labels = result.get("labels", working_labels)
                    reason = result.get("reason", "")

                    if set(new_labels) != set(working_labels):
                        changes_log.append({
                            "row_idx": row_idx,
                            "pair_idx": pair_idx,
                            "old_labels": working_labels,
                            "new_labels": new_labels,
                            "reason": reason,
                        })
                        working_labels = new_labels
                        changed_count += 1

                except Exception as e:
                    error_count += 1
                    print(f"  ERROR row {row_idx}: {e}")
                    continue

                # Rate limit
                time.sleep(0.1)

        # Update dataframe
        df.at[row_idx, "Labels"] = " | ".join(working_labels)
        df.at[row_idx, "Label_Count"] = len(working_labels)

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{total} samples, {changed_count} changed, {error_count} errors")

    # Save results
    print(f"\nDone! {changed_count} labels changed, {error_count} errors")

    # Save relabeled data
    df_out = df.drop(columns=["label_list", "label_set"])
    df_out.to_excel(args.output, index=False)
    print(f"Saved relabeled data to: {args.output}")

    # Save change log
    with open(args.log, "w", encoding="utf-8") as f:
        json.dump(changes_log, f, ensure_ascii=False, indent=2)
    print(f"Saved change log to: {args.log} ({len(changes_log)} changes)")


if __name__ == "__main__":
    main()
