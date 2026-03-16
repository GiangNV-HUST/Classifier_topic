"""
Keyword Features for Multi-label Topic Classification

Provides discriminative keyword matching per label to supplement
PhoBERT embeddings. Keywords are designed based on:
- Official topic descriptions (data/Chủ đề Chat Onl.xlsx)
- Real conversation patterns (DataClean_Combined_FINAL.xlsx)
- Ambiguous pair analysis (scripts/export_ambiguous.py)
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import NUM_LABELS


# Keywords per label — designed to discriminate confusable pairs
LABEL_KEYWORDS: dict[int, list[str]] = {
    # 0 - Thẻ cào (F1=0.87 ✓)
    0: ["thẻ cào", "mã thẻ", "nạp thẻ", "thẻ không nạp", "mệnh giá thẻ",
        "trúng thưởng"],

    # 1 - SPDV chung (F1=0.43 ✗ — nhầm với label 2)
    # Signal: hỏi CHUNG, không gắn thuê bao cụ thể
    1: ["gói nào", "giá bao nhiêu", "có gói", "danh sách gói",
        "áp dụng cho", "chương trình khuyến mại", "ngày vàng",
        "chính sách", "điều kiện đăng ký", "ưu đãi gì",
        "tư vấn gói", "gói tháng nào"],

    # 2 - SPDV thuê bao (F1=0.33 ✗ — nhầm với label 1)
    # Signal: gắn thuê bao cụ thể ("của tôi", "số tôi", "đang dùng")
    2: ["của tôi", "số tôi", "thuê bao của", "tài khoản tôi",
        "gói tôi đang", "gói đang sử dụng", "dung lượng còn",
        "ưu đãi còn", "hết hạn chưa", "số dư", "lịch sử giao dịch",
        "hợp đồng của", "gói hiện tại của", "đang dùng gói",
        "kiểm tra gói cước của"],

    # 3 - Đăng ký mới (F1=0.36 ✗ — nhầm với label 5)
    # Signal: LẦN ĐẦU, chưa từng có dịch vụ
    3: ["lắp đặt mới", "lắp mới", "mở mới", "lắp mạng",
        "chưa có internet", "chưa có dịch vụ", "cần lắp",
        "muốn lắp", "đăng ký mạng", "đăng ký thêm gói",
        "đăng ký mới"],

    # 4 - Thay đổi TT (F1=0.61)
    # Signal: thay đổi thông tin HÀNH CHÍNH
    4: ["thay đổi tên", "đổi tên", "đổi địa chỉ", "chuyển địa chỉ",
        "đổi số điện thoại", "đổi email", "thay đổi thanh toán",
        "thu tại nhà", "đổi hình thức", "chuyển chủ",
        "dịch chuyển", "tách mã thanh toán", "đổi thông tin"],

    # 5 - Gia hạn (F1=0.59 — nhầm với label 3)
    # Signal: gói ĐÃ TỒN TẠI/HẾT HẠN, muốn DUY TRÌ TIẾP
    5: ["gia hạn", "hết hạn", "tái tục", "duy trì",
        "tiếp tục dùng", "thanh toán cước", "nợ cước",
        "smartca", "hóa đơn điện tử", "bhxh",
        "đóng theo 6 tháng", "đóng theo 1 năm"],

    # 6 - Khôi phục (F1=0.64)
    6: ["khôi phục", "mở khóa", "bị khóa", "tạm khóa",
        "bị tạm dừng", "khóa do nợ", "mở lại dịch vụ"],

    # 7 - Cắt hủy (F1=0.76 ✓)
    7: ["hủy hẳn", "cắt hủy", "thanh lý", "chấm dứt hợp đồng",
        "không dùng nữa", "chuyển mạng giữ số", "hủy dịch vụ",
        "muốn hủy", "hủy gói"],

    # 8 - CL phục vụ (F1=0.53 — nhầm với label 9)
    # Signal: phản ánh NHÂN VIÊN, CON NGƯỜI
    8: ["thái độ", "nhân viên", "tổng đài viên", "kỹ thuật viên",
        "tư vấn viên", "ngắt cuộc gọi", "chờ lâu", "không lịch sự",
        "phục vụ kém", "giao dịch viên", "điện thoại viên",
        "thu cước"],

    # 9 - CL dịch vụ (F1=0.42 ✗ — nhầm với label 10, 13)
    # Signal: dịch vụ CỐ ĐỊNH vẫn hoạt động nhưng kém
    9: ["internet chậm", "mytv nhòe", "mytv lag", "mất kênh",
        "chất lượng kém", "không ổn định", "tốc độ chậm",
        "không gọi được", "không nhận được", "không nhắn tin",
        "bị chặn", "báo lỗi", "siptrunk"],

    # 10 - CL mạng (F1=0.63 — nhầm với label 9)
    # Signal: mạng DI ĐỘNG, phủ sóng, vị trí địa lý
    10: ["sóng yếu", "mất sóng", "không có sóng", "4g kém",
         "3g chậm", "5g", "phủ sóng", "di động",
         "khu vực", "địa bàn", "cột sóng",
         "data di động", "mạng di động"],

    # 11 - Cước (F1=0.55)
    11: ["trừ tiền", "bị trừ", "cước cao", "tính nhầm", "tính sai",
         "cước bất thường", "nạp tiền nhưng", "hóa đơn sai",
         "thanh toán rồi mà vẫn"],

    # 12 - Hỗ trợ KT (F1=0.51 — nhầm với label 13)
    # Signal: hướng dẫn SỬ DỤNG, dịch vụ VẪN HOẠT ĐỘNG
    12: ["hướng dẫn", "cách làm", "cấu hình", "đổi mật khẩu",
         "cài đặt", "sử dụng như thế nào", "nhờ hỗ trợ",
         "smartca", "econtract", "chữ ký số", "hđđt",
         "tiền xử lý"],

    # 13 - Báo hỏng (F1=0.63 — nhầm với label 9, 12)
    # Signal: MẤT HOÀN TOÀN, thiết bị hư hỏng
    13: ["mất kết nối", "modem không lên", "modem hỏng", "đứt cáp",
         "mất hoàn toàn", "không hoạt động", "báo hỏng",
         "mất hẳn", "không lên đèn", "sự cố ngoại vi",
         "wifi không", "không truy cập", "not working",
         "tự nhiên không"],
}


def extract_keyword_features(text: str) -> list[float]:
    """Extract binary keyword match features per label.

    Args:
        text: Preprocessed conversation text

    Returns:
        List of 14 floats (1.0 if any keyword matched, 0.0 otherwise)
    """
    text_lower = text.lower()
    features = []
    for label_idx in range(NUM_LABELS):
        keywords = LABEL_KEYWORDS.get(label_idx, [])
        match = any(kw in text_lower for kw in keywords)
        features.append(1.0 if match else 0.0)
    return features


if __name__ == "__main__":
    # Test keyword extraction
    test_cases = [
        "tôi muốn gia hạn gói cước của tôi",
        "cho e hỏi có gói nào rẻ không",
        "wifi nhà e tự nhiên không truy cập được",
        "sóng 4g khu vực nhà em yếu lắm",
        "nhân viên kỹ thuật thái độ kém quá",
        "tôi muốn lắp mạng mới cho nhà",
    ]

    from config import TOPIC_SHORT_NAMES

    for text in test_cases:
        features = extract_keyword_features(text)
        matched = [TOPIC_SHORT_NAMES[i] for i, f in enumerate(features) if f > 0]
        print(f"Text: {text}")
        print(f"  Matched: {matched}")
        print(f"  Features: {features}")
        print()
