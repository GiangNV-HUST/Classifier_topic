"""
Relabel ambiguous samples using Gemini (standalone, BATCH processing).

Gom nhiều samples cùng pair vào 1 request để giảm số API calls.
VD: 1,316 samples / 5 per batch = ~264 requests thay vì 1,316.

Usage:
    pip install pandas openpyxl google-generativeai
    python relabel_ambiguous_gemini.py --api-key YOUR_GOOGLE_API_KEY
    python relabel_ambiguous_gemini.py --api-key YOUR_KEY --dry-run
    python relabel_ambiguous_gemini.py --api-key YOUR_KEY --batch-size 5
    python relabel_ambiguous_gemini.py --api-key YOUR_KEY --pair 2
    python relabel_ambiguous_gemini.py --api-key YOUR_KEY --resume

Output:
    ambiguous_samples_labeled.xlsx  (with decision + new_labels filled)
    relabel_log.json               (change log)
"""

import argparse
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import io

# Fix Windows cp1252 encoding for Vietnamese output
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import google.generativeai as genai

# ============================================================================
# 21 VALID LABELS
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
]
VALID_SET = set(ALL_LABELS)

# ============================================================================
# 15 AMBIGUOUS PAIRS + DISAMBIGUATION RULES
# (pair_stt matches the pair_stt column in ambiguous_samples.xlsx)
# ============================================================================
PAIR_RULES = {
    1: {
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": (
            "Label A (CL dịch vụ): dịch vụ VẪN HOẠT ĐỘNG nhưng chất lượng kém "
            "(chậm, yếu, nhòe, không ổn định). "
            "Label B (Báo hỏng): dịch vụ MẤT HOÀN TOÀN hoặc thiết bị hư hỏng "
            "(mất kết nối, modem không lên đèn, đứt cáp). "
            "Nếu vừa kém vừa mất → gán cả hai."
        ),
    },
    2: {
        "label_a": "Khách hàng phản ánh về chất lượng dịch vụ",
        "label_b": "Khách hàng phản ánh về chất lượng mạng",
        "rule": (
            "Label A (CL dịch vụ): chất lượng dịch vụ CỐ ĐỊNH "
            "(BRCĐ, MyTV, 1800/1900, siptrunk - tốc độ Internet chậm, MyTV nhòe/lag). "
            "Label B (CL mạng): MỌI vấn đề mạng DI ĐỘNG "
            "(sóng yếu/mất sóng, không gọi/nhắn tin được, data 3G/4G/5G kém, phủ sóng khu vực). "
            "Nếu vừa có vấn đề dịch vụ cố định vừa mạng di động → gán cả hai."
        ),
    },
    3: {
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",
        "rule": (
            "Label A (SPDV chung): hỏi thông tin CHUNG, không gắn thuê bao cụ thể "
            "(tên gói, giá gói, ưu đãi gói, chính sách). "
            "Label B (SPDV thuê bao): hỏi thông tin GẮN VỚI THUÊ BAO CỤ THỂ "
            "('của tôi', 'số tôi đang dùng', 'tài khoản tôi', còn bao nhiêu ưu đãi, ngày hết hạn). "
            "Nếu vừa hỏi chung vừa hỏi cụ thể thuê bao → gán cả hai."
        ),
    },
    4: {
        "label_a": "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": (
            "Label A (SPDV chung): chỉ muốn BIẾT THÔNG TIN, chưa có ý định mua. "
            "Label B (Đăng ký mới): có ý định MUA/ĐĂNG KÝ rõ ràng "
            "('đăng ký được không?', 'cho tôi lắp', 'muốn dùng gói này'). "
            "Nếu vừa hỏi thông tin vừa có ý đăng ký → gán cả hai."
        ),
    },
    5: {
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng có nhu cầu gia hạn",
        "rule": (
            "Label A (Đăng ký mới): đăng ký LẦN ĐẦU, dịch vụ CHƯA TỪNG CÓ. "
            "Label B (Gia hạn): gói đã TỒN TẠI hoặc HẾT HẠN, muốn DUY TRÌ TIẾP. "
            "LƯU Ý: KH dùng từ 'đăng ký' nhưng gói đã có/hết hạn → Label B."
        ),
    },
    6: {
        "label_a": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "label_b": "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
        "rule": (
            "Label A (Đăng ký mới): KH CHƯA CÓ dịch vụ, mua MỚI. "
            "Label B (Thay đổi gói): KH ĐANG CÓ dịch vụ, muốn THAY ĐỔI/NÂNG/HẠ gói. "
            "Có 'đổi sang', 'nâng lên', 'hạ xuống', 'gói hiện tại'."
        ),
    },
    7: {
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng phản ánh về hóa đơn",
        "rule": (
            "Label A (Cước): phản ánh SỐ TIỀN cước sai, bị trừ tiền không rõ nguyên nhân. "
            "Label B (Hóa đơn): phản ánh THÔNG TIN trên hóa đơn sai hoặc yêu cầu in/xuất hóa đơn. "
            "Nếu vừa phản ánh cước sai vừa liên quan hóa đơn → gán cả hai."
        ),
    },
    8: {
        "label_a": "Khách hàng phản ánh về cước",
        "label_b": "Khách hàng có nhu cầu khôi phục dịch vụ",
        "rule": (
            "Label A (Cước): CHỈ phản ánh tiền sai / bị trừ không rõ. "
            "Label B (Khôi phục): CHỈ muốn MỞ KHÓA dịch vụ đang tạm dừng/tạm khóa. "
            "Nếu vừa phản ánh cước vừa yêu cầu mở khóa → gán cả hai."
        ),
    },
    9: {
        "label_a": "Khách hàng yêu cầu hỗ trợ kỹ thuật",
        "label_b": "Khách hàng báo hỏng dịch vụ",
        "rule": (
            "Label A (Hỗ trợ KT): hướng dẫn SỬ DỤNG, cấu hình, đổi mật khẩu (dịch vụ VẪN CÒN). "
            "Label B (Báo hỏng): dịch vụ MẤT HOÀN TOÀN, thiết bị hỏng, sự cố ngoại vi. "
            "Nếu báo hỏng VÀ nhờ hỗ trợ KT → gán cả hai."
        ),
    },
    10: {
        "label_a": "Khách hàng có nhu cầu tạm dừng",
        "label_b": "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
        "rule": (
            "Label A (Tạm dừng): TẠM THỜI, có ý quay lại ('tạm', 'một thời gian', mốc thời gian). "
            "Label B (Cắt hủy): VĨNH VIỄN ('hủy hẳn', 'không dùng nữa', 'thanh lý')."
        ),
    },
    11: {
        "label_a": "Khách hàng muốn tra cứu chương trình Vinaphone Plus",
        "label_b": "Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng",
        "rule": (
            "Label A (Vinaphone Plus): CHỈ HỎI thông tin điểm, chương trình. "
            "Label B (Đổi điểm): có hành động CỤ THỂ muốn ĐỔI ĐIỂM lấy quà/gói cước. "
            "Nếu hỏi điểm VÀ muốn đổi → gán cả hai."
        ),
    },
    12: {
        "label_a": "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế",
        "label_b": "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
        "rule": (
            "Label A (CVQT): ưu tiên TUYỆT ĐỐI khi có dấu hiệu: 'roaming', 'đi nước ngoài', "
            "'chuyển vùng', tên quốc gia, 'gói quốc tế'. "
            "Label B (Đăng ký mới): chỉ khi KHÔNG có context nước ngoài. "
            "Có context nước ngoài + đăng ký → chỉ gán Label A, bỏ Label B."
        ),
    },
    13: {
        "label_a": "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",
        "label_b": "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
        "rule": (
            "Label A (Thay đổi TT): thay đổi THÔNG TIN (tên, địa chỉ, hình thức thanh toán). "
            "Label B (Thay đổi gói): thay đổi GÓI CƯỚC/DỊCH VỤ (nâng/hạ, ghép/rã gói). "
            "Nếu vừa đổi thông tin vừa đổi gói → gán cả hai."
        ),
    },
    14: {
        "label_a": "Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế",
        "label_b": "Khách hàng phản ánh về chất lượng mạng",
        "rule": (
            "Label A (CVQT): ưu tiên TUYỆT ĐỐI khi có bất kỳ dấu hiệu QUỐC TẾ "
            "(roaming, nước ngoài, chuyển vùng, tên quốc gia, sóng ở nước ngoài). "
            "Label B (CL mạng): chỉ dùng cho mạng di động TRONG NƯỚC. "
            "Có context quốc tế → gán Label A, BỎ Label B."
        ),
    },
    15: {
        "label_a": "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
        "label_b": "Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ",
        "rule": (
            "Label A (Cắt hủy): HỦY HẲN, không dùng nữa, thanh lý. "
            "Label B (Thay đổi gói): CHUYỂN ĐỔI từ gói này sang gói khác "
            "(kể cả hủy gói cũ + đăng ký gói mới). "
            "Nếu vừa hủy hẳn 1 DV vừa đổi gói DV khác → gán cả hai."
        ),
    },
    # Special: over-labeled & unclassified
    0: {
        "label_a": "N/A",
        "label_b": "N/A",
        "rule": "Gán lại toàn bộ labels phù hợp cho cuộc hội thoại này.",
    },
    99: {
        "label_a": "N/A",
        "label_b": "N/A",
        "rule": "Sample có quá nhiều labels. Kiểm tra và giữ lại CHỈ các labels thực sự phù hợp.",
    },
}

# ============================================================================
# PROMPTS
# ============================================================================
SYSTEM_PROMPT_PAIR = """Bạn là chuyên gia gán nhãn dữ liệu dịch vụ khách hàng VNPT.

NHIỆM VỤ: Đọc NHIỀU cuộc hội thoại và quyết định nhãn ĐÚNG cho TỪNG cuộc, dựa trên quy tắc phân biệt.

NGUYÊN TẮC:
- Giữ nguyên nhãn KHÔNG liên quan đến cặp nhập nhằng đang xét
- Chỉ sửa/xóa/thêm nhãn trong cặp nhập nhằng
- Một cuộc hội thoại có thể có NHIỀU nhãn (multi-label)
- Chỉ dùng nhãn trong danh sách hợp lệ
- Trả lời ĐÚNG format JSON array, KHÔNG giải thích thêm"""

LABELS_LIST = "\n".join(f"  {i+1}. {l}" for i, l in enumerate(ALL_LABELS))

SYSTEM_PROMPT_FULL = f"""Bạn là chuyên gia gán nhãn dữ liệu dịch vụ khách hàng VNPT.

NHIỆM VỤ: Đọc NHIỀU cuộc hội thoại và gán lại TOÀN BỘ nhãn phù hợp cho TỪNG cuộc.

DANH SÁCH 21 NHÃN HỢP LỆ:
{LABELS_LIST}

NGUYÊN TẮC:
- Chỉ gán nhãn từ danh sách trên
- Một cuộc hội thoại có thể có NHIỀU nhãn
- Thường có 1-3 nhãn, hiếm khi > 4
- Trả lời ĐÚNG format JSON array, KHÔNG giải thích thêm"""


# ============================================================================
# BATCH PROMPT BUILDERS
# ============================================================================
def build_batch_pair_prompt(samples, pair):
    """Build prompt for a batch of samples from the same pair.

    samples: list of dicts with keys: id, conversation, current_labels
    pair: dict with keys: label_a, label_b, rule
    """
    header = f"""CẶP NHÃN NHẬP NHẰNG cần xem xét:
- Label A: {pair['label_a']}
- Label B: {pair['label_b']}

QUY TẮC PHÂN BIỆT:
{pair['rule']}

Dựa trên quy tắc, với MỖI cuộc hội thoại bên dưới, quyết định:
1. Giữ Label A, bỏ Label B
2. Giữ Label B, bỏ Label A
3. Giữ cả hai (nếu cuộc hội thoại thỏa mãn cả hai)

"labels" = TOÀN BỘ nhãn đúng (bao gồm cả nhãn không liên quan đến cặp nhập nhằng).

"""
    conversations = []
    for s in samples:
        conversations.append(
            f'--- SAMPLE {s["id"]} ---\n'
            f'Nhãn hiện tại: {json.dumps(s["current_labels"], ensure_ascii=False)}\n'
            f'Cuộc hội thoại:\n"""\n{s["conversation"][:3000]}\n"""'
        )

    footer = f"""

Trả lời JSON array, MỖI phần tử tương ứng 1 sample theo THỨ TỰ:
[
  {{"id": <sample_id>, "labels": ["nhãn 1", ...], "reason": "lý do ngắn gọn"}},
  ...
]

QUAN TRỌNG: Trả về ĐÚNG {len(samples)} phần tử, đúng thứ tự id."""

    return header + "\n\n".join(conversations) + footer


def build_batch_full_prompt(samples):
    """Build prompt for a batch of over-labeled/unclassified samples."""
    conversations = []
    for s in samples:
        conversations.append(
            f'--- SAMPLE {s["id"]} ---\n'
            f'Nhãn hiện tại (có thể sai): {json.dumps(s["current_labels"], ensure_ascii=False)}\n'
            f'Cuộc hội thoại:\n"""\n{s["conversation"][:3000]}\n"""'
        )

    footer = f"""

Hãy gán lại TOÀN BỘ nhãn phù hợp cho TỪNG cuộc hội thoại.
Thường có 1-3 nhãn, hiếm khi > 4.

Trả lời JSON array, MỖI phần tử tương ứng 1 sample theo THỨ TỰ:
[
  {{"id": <sample_id>, "labels": ["nhãn 1", ...], "reason": "lý do ngắn gọn"}},
  ...
]

QUAN TRỌNG: Trả về ĐÚNG {len(samples)} phần tử, đúng thứ tự id."""

    return "\n\n".join(conversations) + footer


# ============================================================================
# API CALL
# ============================================================================
def call_gemini(model, system_prompt, user_prompt, max_tokens=2000, max_retries=3):
    """Call Gemini API with retry logic."""
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    text = ""

    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                full_prompt,
                generation_config={
                    "temperature": 0.0,
                    "max_output_tokens": max_tokens,
                    "response_mime_type": "application/json",
                },
            )
            text = response.text.strip()
            result = json.loads(text)
            return result
        except json.JSONDecodeError:
            # Try to extract JSON array
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            # Try single object
            match = re.search(r'\{[^{}]*"labels"\s*:\s*\[.*?\].*?\}', text, re.DOTALL)
            if match:
                return [json.loads(match.group())]
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception as e:
            err_str = str(e).lower()
            if "429" in str(e) or "quota" in err_str or "resource" in err_str:
                wait = 2 ** (attempt + 2)
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def validate_labels(labels):
    """Validate and clean labels."""
    cleaned = []
    for l in labels:
        l = l.strip()
        if l in VALID_SET:
            cleaned.append(l)
    return cleaned


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Relabel ambiguous VNPT samples using Gemini (BATCH mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python relabel_ambiguous_gemini.py --api-key AIza...
  python relabel_ambiguous_gemini.py --api-key AIza... --dry-run
  python relabel_ambiguous_gemini.py --api-key AIza... --batch-size 5
  python relabel_ambiguous_gemini.py --api-key AIza... --pair 2
  python relabel_ambiguous_gemini.py --api-key AIza... --resume
        """,
    )
    parser.add_argument("--api-key", type=str, default="",
                        help="Google API key (or set GOOGLE_API_KEY env var)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview without API calls")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Max samples to process (0=all)")
    parser.add_argument("--pair", type=int, default=-1,
                        help="Only process specific pair_stt (-1=all)")
    parser.add_argument("--model", type=str, default="gemini-2.0-flash",
                        help="Gemini model name (default: gemini-2.0-flash)")
    parser.add_argument("--input", type=str, default="data/ambiguous_samples.xlsx",
                        help="Input Excel file")
    parser.add_argument("--output", type=str, default="data/ambiguous_samples_labeled.xlsx",
                        help="Output Excel file")
    parser.add_argument("--log", type=str, default="data/relabel_log.json",
                        help="Change log JSON file")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--batch-size", type=int, default=5,
                        help="Samples per API request (default: 5)")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="Save checkpoint every N samples (default: 50)")
    parser.add_argument("--rpm", type=int, default=15,
                        help="Requests per minute limit")
    args = parser.parse_args()

    # --- Resolve paths relative to script location ---
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    input_path = Path(args.input)
    output_path = Path(args.output)
    log_path = Path(args.log)

    if not input_path.is_absolute():
        input_path = project_dir / input_path
    if not output_path.is_absolute():
        output_path = project_dir / output_path
    if not log_path.is_absolute():
        log_path = project_dir / log_path

    # --- Load data ---
    print(f"Loading {input_path}...")
    df = pd.read_excel(str(input_path))
    print(f"Total: {len(df)} samples")

    # Filter by pair
    if args.pair >= 0:
        df = df[df['pair_stt'] == args.pair].copy()
        df.reset_index(drop=True, inplace=True)
        print(f"Filtered to pair {args.pair}: {len(df)} samples")

    # Resume from checkpoint
    checkpoint_path = output_path.with_name(output_path.stem + "_checkpoint.xlsx")
    start_idx = 0
    if args.resume and checkpoint_path.exists():
        df_cp = pd.read_excel(str(checkpoint_path))
        processed_count = df_cp['decision'].notna().sum()
        start_idx = processed_count
        for col in ['decision', 'new_labels']:
            if col in df_cp.columns:
                df[col] = df_cp[col]
        print(f"Resumed from checkpoint: {start_idx} already processed")

    # Limit
    end_idx = min(start_idx + args.max_samples, len(df)) if args.max_samples > 0 else len(df)
    remaining = end_idx - start_idx

    if remaining <= 0:
        print("Nothing to process.")
        return

    # --- Group samples by pair_stt for batch processing ---
    # Build list of (df_index, pair_stt) for samples to process
    work_items = []
    for i in range(start_idx, end_idx):
        work_items.append((i, int(df.iloc[i]['pair_stt'])))

    # Group consecutive samples by pair_stt into batches
    batches = []
    current_pair = None
    current_batch = []
    for idx, pair_stt in work_items:
        if pair_stt != current_pair or len(current_batch) >= args.batch_size:
            if current_batch:
                batches.append((current_pair, current_batch))
            current_batch = [idx]
            current_pair = pair_stt
        else:
            current_batch.append(idx)
    if current_batch:
        batches.append((current_pair, current_batch))

    total_batches = len(batches)
    est_time = total_batches / args.rpm  # minutes
    print(f"To process: {remaining} samples in {total_batches} batches "
          f"(batch_size={args.batch_size})")
    print(f"Estimated time: ~{est_time:.0f} min at {args.rpm} rpm")

    # --- Dry run ---
    if args.dry_run:
        print(f"\n=== DRY RUN (no API calls) ===")
        print(f"\nBatch breakdown by pair:")
        pair_counts = {}
        for pair_stt, indices in batches:
            pair_counts[pair_stt] = pair_counts.get(pair_stt, 0) + len(indices)
        for pair_stt in sorted(pair_counts.keys()):
            n = pair_counts[pair_stt]
            n_batches = math.ceil(n / args.batch_size)
            pair_name = df[df['pair_stt'] == pair_stt].iloc[0]['pair_name'] if pair_stt in df['pair_stt'].values else "?"
            print(f"  Pair {pair_stt:2d} ({pair_name}): "
                  f"{n} samples -> {n_batches} batches")

        print(f"\nFirst 3 batches preview:")
        for b_idx, (pair_stt, indices) in enumerate(batches[:3]):
            print(f"\n  Batch {b_idx+1}: Pair {pair_stt}, {len(indices)} samples")
            for idx in indices[:2]:
                row = df.iloc[idx]
                chat = str(row['chat_history'])[:100].replace('\n', ' ')
                print(f"    [{idx}] {str(row['current_labels'])[:80]}")
                print(f"         {chat}...")
            if len(indices) > 2:
                print(f"    ... +{len(indices)-2} more")
        if total_batches > 3:
            print(f"\n  ... and {total_batches - 3} more batches")
        return

    # --- Initialize Gemini ---
    api_key = args.api_key or os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("ERROR: No API key. Use --api-key YOUR_KEY or set GOOGLE_API_KEY env var.")
        sys.exit(1)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(args.model)
    print(f"Using model: {args.model}")
    print(f"Rate limit: {args.rpm} requests/min")
    print(f"Batch size: {args.batch_size} samples/request")
    print()

    # --- Process batches ---
    min_interval = 60.0 / args.rpm
    changes_log = []
    changed_count = 0
    error_count = 0
    processed_count = 0
    last_req = 0
    t_start = time.time()

    for b_idx, (pair_stt, indices) in enumerate(batches):
        # Build batch samples
        samples = []
        for idx in indices:
            row = df.iloc[idx]
            samples.append({
                "id": idx,
                "conversation": str(row['chat_history']),
                "current_labels": [l.strip() for l in str(row['current_labels']).split('|') if l.strip()],
            })

        # Rate limiting
        elapsed = time.time() - last_req
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        try:
            # Build prompt and call API
            if pair_stt in (0, 99):
                max_tokens = 300 * len(samples)
                results = call_gemini(
                    model, SYSTEM_PROMPT_FULL,
                    build_batch_full_prompt(samples),
                    max_tokens=max_tokens,
                )
            else:
                pair = PAIR_RULES.get(pair_stt)
                if not pair:
                    print(f"  WARNING: Unknown pair_stt={pair_stt}, skipping batch {b_idx+1}")
                    continue
                max_tokens = 300 * len(samples)
                results = call_gemini(
                    model, SYSTEM_PROMPT_PAIR,
                    build_batch_pair_prompt(samples, pair),
                    max_tokens=max_tokens,
                )

            last_req = time.time()

            # Handle response: could be a list, a single dict, or None
            if results is None:
                results = []
            elif isinstance(results, dict):
                results = [results]

            # Map results back to samples
            for s_idx, sample in enumerate(samples):
                idx = sample["id"]
                current_labels = sample["current_labels"]

                # Find matching result
                if s_idx < len(results):
                    r = results[s_idx]
                    new_labels = validate_labels(r.get("labels", current_labels))
                    reason = r.get("reason", "")
                else:
                    # Missing result for this sample
                    new_labels = current_labels
                    reason = "MISSING_IN_BATCH_RESPONSE"
                    error_count += 1

                if not new_labels:
                    new_labels = current_labels

                # Decision
                old_set = set(current_labels)
                new_set = set(new_labels)
                if old_set == new_set:
                    decision = "keep"
                else:
                    removed = old_set - new_set
                    added = new_set - old_set
                    parts = []
                    if removed:
                        parts.append("remove: " + str(list(removed)))
                    if added:
                        parts.append("add: " + str(list(added)))
                    decision = "; ".join(parts)
                    changed_count += 1

                df.at[df.index[idx], 'decision'] = decision
                df.at[df.index[idx], 'new_labels'] = " | ".join(new_labels)

                changes_log.append({
                    "index": idx,
                    "original_row": int(df.iloc[idx]['original_row']),
                    "pair_stt": pair_stt,
                    "old_labels": current_labels,
                    "new_labels": new_labels,
                    "decision": decision,
                    "reason": reason,
                })

        except Exception as e:
            error_count += len(indices)
            print(f"  ERROR batch {b_idx+1} (pair {pair_stt}, {len(indices)} samples): {e}")
            traceback.print_exc()
            for idx in indices:
                df.at[df.index[idx], 'decision'] = f"ERROR: {str(e)[:100]}"

        processed_count += len(indices)

        # Progress every 5 batches
        if (b_idx + 1) % 5 == 0 or (b_idx + 1) == total_batches:
            elapsed_total = time.time() - t_start
            speed = processed_count / elapsed_total * 60 if elapsed_total > 0 else 0
            eta = (remaining - processed_count) / speed if speed > 0 else 0
            print(f"  Batch [{b_idx+1}/{total_batches}] "
                  f"samples [{processed_count}/{remaining}] ({processed_count/remaining*100:.0f}%) "
                  f"changed={changed_count} errors={error_count} "
                  f"speed={speed:.0f}/min ETA={eta:.0f}min")

        # Checkpoint
        if processed_count % args.checkpoint_every == 0 and processed_count > 0:
            df.to_excel(str(checkpoint_path), index=False)
            with open(str(log_path), "w", encoding="utf-8") as f:
                json.dump(changes_log, f, ensure_ascii=False, indent=2)
            print(f"  -- Checkpoint saved ({processed_count} processed)")

    # --- Save ---
    elapsed_total = time.time() - t_start
    print(f"\nDone in {elapsed_total/60:.1f} min! "
          f"{changed_count} changed, {error_count} errors out of {remaining}")

    df.to_excel(str(output_path), index=False)
    print(f"Saved: {output_path}")

    if checkpoint_path.exists() and end_idx >= len(df):
        checkpoint_path.unlink()
        print("Checkpoint removed (complete)")

    with open(str(log_path), "w", encoding="utf-8") as f:
        json.dump(changes_log, f, ensure_ascii=False, indent=2)
    print(f"Log: {log_path} ({len(changes_log)} entries)")

    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Total processed: {remaining}")
    print(f"API requests: {total_batches} (batch_size={args.batch_size})")
    print(f"Changed: {changed_count} ({changed_count/remaining*100:.1f}%)")
    print(f"Kept: {remaining - changed_count - error_count}")
    print(f"Errors: {error_count}")
    print()
    if changed_count > 0:
        print("Top changes:")
        decisions = df['decision'].value_counts()
        for d, count in decisions.head(10).items():
            if pd.notna(d) and d != "keep":
                print(f"  {count:4d} | {str(d)[:70]}")


if __name__ == "__main__":
    main()
