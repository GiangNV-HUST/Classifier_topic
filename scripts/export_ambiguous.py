"""
Export ambiguous samples to Excel for review/relabeling.

Output: data/ambiguous_samples.xlsx
- Each row = 1 sample that has co-occurring ambiguous label pair
- Columns: row index, conversation, current labels, ambiguous pair, rule, new_labels (empty for manual fill)
"""

import sys
import io
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ============================================================================
# 12 ambiguous pairs
# ============================================================================
AMBIGUOUS_PAIRS = [
    {
        "stt": 1,
        "name": "CL dich vu vs Bao hong",
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": "A = vẫn hoạt động nhưng kém (chậm, yếu, nhòe). B = mất hoàn toàn / thiết bị hư. Cả hai nếu vừa kém vừa mất.",
    },
    {
        "stt": 2,
        "name": "CL dich vu vs CL mang",
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng phản ánh về chất lượng mạng",
        "rule": "A = chất lượng kém khi đã có sóng. B = vấn đề phủ sóng theo khu vực địa lý. Cả hai nếu cả hai điều kiện.",
    },
    {
        "stt": 3,
        "name": "SPDV chung vs SPDV thue bao",
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",
        "rule": "A = hỏi thông tin chung (giá gói, tên gói). B = hỏi gắn thuê bao cụ thể ('của tôi', 'số tôi đang dùng').",
    },
    {
        "stt": 4,
        "name": "SPDV chung vs Dang ky moi",
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": "A = chỉ hỏi thông tin, chưa có ý mua. B = có ý định đăng ký rõ ràng. Cả hai nếu vừa hỏi vừa muốn đăng ký.",
    },
    {
        "stt": 5,
        "name": "Dang ky moi vs Gia han",
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng có nhu cầu gia hạn",
        "rule": "A = đăng ký lần đầu, chưa từng có. B = gói đã tồn tại/hết hạn, muốn duy trì. KH nói 'đăng ký' nhưng gói đã có → B.",
    },
    {
        "stt": 6,
        "name": "Dang ky moi vs Thay doi goi",
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
        "rule": "A = chưa có dịch vụ, mua mới. B = đang có dịch vụ, muốn đổi/nâng/hạ gói.",
    },
    {
        "stt": 7,
        "name": "Phan anh cuoc vs Hoa don",
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng phản ánh về hóa đơn",
        "rule": "A = số tiền trừ sai, tính sai. B = thông tin trên hóa đơn sai, yêu cầu xuất/in hóa đơn VAT.",
    },
    {
        "stt": 8,
        "name": "Phan anh cuoc vs Khoi phuc DV",
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng có nhu cầu khôi phục dịch vụ",
        "rule": "A = chỉ phản ánh tiền sai. B = chỉ muốn mở khóa. Cả hai nếu vừa phản ánh cước vừa yêu cầu mở khóa.",
    },
    {
        "stt": 9,
        "name": "Ho tro KT vs Bao hong",
        "label_a": "Khách hàng yêu cầu hỗ trợ kỹ thuật",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": "A = yêu cầu hướng dẫn, hỗ trợ thực hiện (cách làm, cấu hình). B = chỉ thông báo sự cố, yêu cầu cử KTV. Cả hai nếu cả hai.",
    },
    {
        "stt": 10,
        "name": "Tam dung vs Cat huy",
        "label_a": "Khách hàng có nhu cầu tạm dừng",
        "label_b": "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
        "rule": "A = tạm thời, có ý quay lại ('tạm', 'một thời gian'). B = vĩnh viễn, không tiếp tục ('hủy hẳn', 'thanh lý').",
    },
    {
        "stt": 11,
        "name": "Vinaphone Plus vs Doi diem",
        "label_a": "Khách hàng muốn tra cứu chương trình Vinaphone Plus",
        "label_b": "Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng",
        "rule": "A = chỉ hỏi thông tin điểm. B = muốn đổi cụ thể. Cả hai nếu vừa hỏi vừa muốn đổi.",
    },
    {
        "stt": 12,
        "name": "CVQT vs Dang ky moi",
        "label_a": "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": "A = ưu tiên tuyệt đối khi có context nước ngoài/roaming/quốc tế. B = chỉ khi không có context quốc tế.",
    },
]


def main():
    df = pd.read_excel(DATA_DIR / "DataClean_Combined_grouped.xlsx")

    def parse_labels(s):
        if pd.isna(s):
            return set()
        return set(l.strip() for l in s.split(" | "))

    df["label_set"] = df["Labels"].apply(parse_labels)

    # Collect ambiguous rows
    rows = []
    for pair in AMBIGUOUS_PAIRS:
        la, lb = pair["label_a"], pair["label_b"]
        for idx in range(len(df)):
            ls = df.at[idx, "label_set"]
            if la in ls and lb in ls:
                rows.append({
                    "original_row": idx,
                    "pair_stt": pair["stt"],
                    "pair_name": pair["name"],
                    "label_a": pair["label_a"],
                    "label_b": pair["label_b"],
                    "rule": pair["rule"],
                    "current_labels": df.at[idx, "Labels"],
                    "label_count": df.at[idx, "Label_Count"],
                    "chat_history": df.at[idx, "Chat History"],
                    "decision": "",  # empty - to be filled manually or by LLM
                    "new_labels": "",  # empty - to be filled
                })

    out = pd.DataFrame(rows)

    # Sort by pair_stt, then original_row
    out.sort_values(["pair_stt", "original_row"], inplace=True, ignore_index=True)

    output_path = DATA_DIR / "ambiguous_samples.xlsx"
    out.to_excel(output_path, index=False)

    # Summary
    print(f"Exported {len(out)} ambiguous entries to: {output_path}")
    print()
    print("=== Summary by pair ===")
    for pair in AMBIGUOUS_PAIRS:
        count = len(out[out["pair_stt"] == pair["stt"]])
        print(f"  STT {pair['stt']:2d}: {pair['name']:35s} -> {count:4d}")
    print(f"\n  Total entries: {len(out)}")
    print(f"  Unique samples: {out['original_row'].nunique()}")
    print()
    print("Columns in output:")
    print("  - original_row: row index in original data")
    print("  - pair_stt, pair_name: which ambiguous pair")
    print("  - label_a, label_b: the two conflicting labels")
    print("  - rule: disambiguation rule")
    print("  - current_labels: all current labels")
    print("  - chat_history: conversation text")
    print("  - decision: (EMPTY) fill with: 'A' / 'B' / 'AB' / custom")
    print("  - new_labels: (EMPTY) fill with corrected full label string")


if __name__ == "__main__":
    main()
