"""
Post-processing Rules for Multi-label Topic Classification

Adjusts model probabilities based on keyword detection and
label constraint rules. Applied AFTER sigmoid, BEFORE threshold.

Rules designed based on:
- Official topic descriptions (data/Chủ đề Chat Onl.xlsx)
- 12 ambiguous pair analysis
- Real conversation patterns
"""

import re
import numpy as np


def apply_postprocess_rules(probs: np.ndarray, text: str) -> np.ndarray:
    """Adjust probabilities based on keyword rules and constraints.

    Args:
        probs: (14,) probability vector after sigmoid
        text: Preprocessed conversation text

    Returns:
        probs: (14,) adjusted probability vector
    """
    probs = probs.copy()
    text_lower = text.lower()

    # =================================================================
    # RULE 1: SPDV thuê bao (2) vs SPDV chung (1)
    # Mô tả: "KH hỏi gắn thuê bao ('của tôi', 'số tôi') → Label 2"
    # =================================================================
    subscriber_kw = [
        "của tôi", "số tôi", "thuê bao của", "tài khoản tôi",
        "gói tôi đang", "gói đang sử dụng", "dung lượng còn",
        "ưu đãi còn", "hết hạn chưa", "đang dùng gói",
    ]
    general_kw = [
        "gói nào", "giá bao nhiêu", "có gói nào", "danh sách gói",
        "áp dụng cho", "điều kiện",
    ]
    has_sub = any(kw in text_lower for kw in subscriber_kw)
    has_gen = any(kw in text_lower for kw in general_kw)

    if has_sub:
        probs[2] = min(probs[2] * 1.5, 0.95)
        probs[1] *= 0.6
    elif has_gen and not has_sub:
        probs[1] = min(probs[1] * 1.3, 0.95)
        probs[2] *= 0.7

    # =================================================================
    # RULE 2: Đăng ký mới (3) vs Gia hạn (5)
    # Mô tả: "Label 3 = LẦN ĐẦU. Label 5 = ĐÃ TỒN TẠI/HẾT HẠN"
    # Override: "đăng ký" + context hết hạn = gia hạn
    # =================================================================
    new_kw = [
        "lắp đặt mới", "lắp mới", "mở mới", "lắp mạng",
        "chưa có internet", "chưa có dịch vụ", "cần lắp", "muốn lắp",
    ]
    renew_kw = [
        "gia hạn", "hết hạn", "tái tục", "duy trì",
        "tiếp tục dùng", "gói cũ", "gói đang dùng hết",
    ]
    has_new = any(kw in text_lower for kw in new_kw)
    has_renew = any(kw in text_lower for kw in renew_kw)

    if has_new and not has_renew:
        probs[3] = min(probs[3] * 1.4, 0.95)
        probs[5] *= 0.6
    if has_renew and not has_new:
        probs[5] = min(probs[5] * 1.4, 0.95)
        probs[3] *= 0.6

    # Override: "đăng ký" + "hết hạn/gói cũ/gói đang" → gia hạn
    if re.search(r"đăng ký.{0,30}(hết hạn|gói cũ|gói đang)", text_lower):
        probs[5] = min(probs[5] * 1.3, 0.95)
        probs[3] *= 0.7

    # =================================================================
    # RULE 3: CL dịch vụ (9) vs CL mạng (10) vs Báo hỏng (13)
    # Label 10 = mạng DI ĐỘNG. Label 9 = CỐ ĐỊNH. Label 13 = MẤT HOÀN TOÀN
    # =================================================================
    mobile_kw = [
        "sóng yếu", "mất sóng", "không có sóng", "4g", "3g", "5g",
        "di động", "phủ sóng", "khu vực", "địa bàn", "cột sóng",
    ]
    outage_kw = [
        "mất kết nối", "modem không lên", "modem hỏng", "đứt cáp",
        "mất hoàn toàn", "không hoạt động", "mất hẳn", "báo hỏng",
        "not working", "tự nhiên không",
    ]
    degraded_kw = [
        "internet chậm", "mytv nhòe", "mytv lag", "mất kênh",
        "tốc độ chậm", "không ổn định",
    ]
    has_mobile = any(kw in text_lower for kw in mobile_kw)
    has_outage = any(kw in text_lower for kw in outage_kw)
    has_degraded = any(kw in text_lower for kw in degraded_kw)

    if has_mobile:
        probs[10] = min(probs[10] * 1.4, 0.95)
        probs[9] *= 0.7
    if has_outage:
        probs[13] = min(probs[13] * 1.4, 0.95)
        probs[9] *= 0.7
    if has_degraded and not has_mobile and not has_outage:
        probs[9] = min(probs[9] * 1.3, 0.95)

    # =================================================================
    # RULE 4: CL phục vụ (8) — phản ánh CON NGƯỜI
    # =================================================================
    staff_kw = [
        "thái độ", "nhân viên", "tổng đài viên", "kỹ thuật viên",
        "ngắt cuộc gọi", "không lịch sự", "phục vụ kém", "chờ lâu",
    ]
    if any(kw in text_lower for kw in staff_kw):
        probs[8] = min(probs[8] * 1.3, 0.95)

    # =================================================================
    # RULE 5: Hỗ trợ KT (12) vs Báo hỏng (13)
    # Label 12 = hướng dẫn (dịch vụ VẪN CÒN). Label 13 = MẤT HOÀN TOÀN
    # =================================================================
    guide_kw = ["hướng dẫn", "cách làm", "cấu hình", "đổi mật khẩu"]
    if any(kw in text_lower for kw in guide_kw) and not has_outage:
        probs[12] = min(probs[12] * 1.3, 0.95)
        probs[13] *= 0.7

    # =================================================================
    # RULE 6: Mutual exclusion (soft constraints)
    # =================================================================

    # Đăng ký mới (3) XOR Gia hạn (5)
    if probs[3] > 0.4 and probs[5] > 0.4:
        if probs[3] > probs[5]:
            probs[5] *= 0.5
        else:
            probs[3] *= 0.5

    # Khôi phục (6) XOR Cắt hủy (7)
    if probs[6] > 0.4 and probs[7] > 0.4:
        if probs[6] > probs[7]:
            probs[7] *= 0.5
        else:
            probs[6] *= 0.5

    return probs


if __name__ == "__main__":
    # Test postprocess rules
    test_cases = [
        ("tôi muốn gia hạn gói cước của tôi",
         "Expect: label 2 boosted, label 5 boosted, label 1 & 3 suppressed"),
        ("có gói nào rẻ hơn không em",
         "Expect: label 1 boosted, label 2 suppressed"),
        ("wifi nhà em tự nhiên không truy cập được",
         "Expect: label 13 boosted, label 9 suppressed"),
        ("sóng 4g khu vực nhà em yếu lắm",
         "Expect: label 10 boosted, label 9 suppressed"),
        ("nhân viên kỹ thuật thái độ kém",
         "Expect: label 8 boosted"),
        ("muốn lắp mạng mới cho nhà",
         "Expect: label 3 boosted, label 5 suppressed"),
    ]

    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from config import TOPIC_SHORT_NAMES

    for text, expected in test_cases:
        probs = np.full(14, 0.5)
        adjusted = apply_postprocess_rules(probs, text)

        print(f"Text: {text}")
        print(f"  {expected}")
        changes = []
        for i in range(14):
            if abs(adjusted[i] - 0.5) > 0.01:
                direction = "↑" if adjusted[i] > 0.5 else "↓"
                changes.append(f"{TOPIC_SHORT_NAMES[i]}: 0.50→{adjusted[i]:.2f} {direction}")
        print(f"  Changes: {', '.join(changes)}")
        print()
