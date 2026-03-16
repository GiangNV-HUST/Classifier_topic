"""
Update label_ambiguity_v2.xlsx with:
1. New columns: Trạng thái (12-label), Co-occur, F1 Label A, F1 Label B
2. Updated severity for pair #9
3. 8 new ambiguity pairs
4. Multi-label chain analysis section
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import copy
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ============================================================================
# Load existing workbook
# ============================================================================
wb = load_workbook('label_ambiguity_v2.xlsx')
ws = wb['Phân tích nhập nhằng']

# ============================================================================
# Style definitions (matching existing)
# ============================================================================
header_font = Font(name='Arial', size=9, bold=True, color='FFFFFF')
header_fill = PatternFill(start_color='2E75B6', end_color='2E75B6', fill_type='solid')
title_font = Font(name='Arial', size=13, bold=True, color='FFFFFF')
title_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')

data_font = Font(name='Arial', size=10)
data_font_bold = Font(name='Arial', size=10, bold=True)
wrap_align = Alignment(wrap_text=True, vertical='top')
center_align = Alignment(wrap_text=True, vertical='center', horizontal='center')

fill_light = PatternFill(start_color='EBF3FB', end_color='EBF3FB', fill_type='solid')
fill_white = PatternFill(start_color='FFFFFF', end_color='FFFFFF', fill_type='solid')
fill_red = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')  # highlight for new rows
fill_green = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')  # chain section

thin_border = Border(
    left=Side(style='thin', color='B4C6E7'),
    right=Side(style='thin', color='B4C6E7'),
    top=Side(style='thin', color='B4C6E7'),
    bottom=Side(style='thin', color='B4C6E7'),
)

# ============================================================================
# 1. ADD NEW COLUMNS: K, L, M, N
# ============================================================================
# First, unmerge title rows so we can re-merge with wider range
for merge_range in list(ws.merged_cells.ranges):
    ws.unmerge_cells(str(merge_range))

# Re-merge title with new column range
ws.merge_cells('A1:N1')
ws.merge_cells('A2:N2')

# Add new column headers in row 3
new_headers = {
    'K': 'Trạng thái\n(12-label)',
    'L': 'Co-occur\ncount',
    'M': 'F1\nLabel A',
    'N': 'F1\nLabel B',
}
for col_letter, header_text in new_headers.items():
    cell = ws[f'{col_letter}3']
    cell.value = header_text
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = center_align
    cell.border = thin_border

# Set column widths for new columns
ws.column_dimensions['K'].width = 18
ws.column_dimensions['L'].width = 10
ws.column_dimensions['M'].width = 8
ws.column_dimensions['N'].width = 8
# Also fix D and I which were too narrow
ws.column_dimensions['D'].width = 24
ws.column_dimensions['I'].width = 36

# ============================================================================
# Data for existing pairs: status, co-occur, F1 scores
# Mapped from original 22-label pairs to current 12-label system
# ============================================================================
existing_updates = {
    # row: (status, co_occur, f1_a, f1_b, new_severity_or_None)
    4:  ("Hợp lệ: [9]↔[11]", 181, 0.64, 0.73, None),          # #1 CL dịch vụ vs Báo hỏng
    5:  ("ĐÃ GỘP → [9] CL dịch vụ/mạng", "—", "—", "—", None),  # #2 CL dịch vụ vs CL mạng
    6:  ("ĐÃ GỘP → [1] Tra cứu SPDV", "—", "—", "—", None),     # #3 SPDV chung vs thuê bao
    7:  ("Hợp lệ: [1]↔[3]", 235, 0.60, 0.47, None),          # #4 Tra cứu vs Đăng ký mới
    8:  ("Hợp lệ: [3]↔[4]", 150, 0.47, 0.65, None),          # #5 Đăng ký mới vs Gia hạn
    9:  ("Label 8 LOẠI → đổi thành [3]↔[2]", 29, 0.47, 0.67, None),  # #6 Đăng ký vs Đổi gói
    10: ("Label 17 LOẠI", "—", 0.60, "—", None),               # #7 Cước vs Hóa đơn
    11: ("Hợp lệ: [10]↔[6]", 44, 0.60, 0.70, None),          # #8 Cước vs Khôi phục DV
    12: ("Hợp lệ: [8]↔[11]", 136, 0.47, 0.73, "🔴 Nghiêm trọng"),  # #9 Hỗ trợ KT vs Báo hỏng -> NÂNG
    13: ("Label 10 LOẠI", "—", "—", 0.75, None),               # #10 Tạm dừng vs Cắt hủy
    14: ("Cả 2 LOẠI", "—", "—", "—", None),                    # #11 Vinaphone Plus vs Đổi điểm
    15: ("Label 21 LOẠI", "—", "—", 0.47, None),               # #12 Chuyển vùng vs Đăng ký mới
}

for row_num, (status, co_occur, f1_a, f1_b, new_severity) in existing_updates.items():
    fill = fill_light if (row_num % 2 == 0) else fill_white

    for col_letter, value in [('K', status), ('L', co_occur), ('M', f1_a), ('N', f1_b)]:
        cell = ws[f'{col_letter}{row_num}']
        cell.value = value
        cell.font = data_font
        cell.alignment = wrap_align
        cell.fill = fill
        cell.border = thin_border

    # Update severity if needed
    if new_severity:
        ws[f'J{row_num}'].value = new_severity

# ============================================================================
# 2. ADD 8 NEW PAIRS (rows 16-23)
# ============================================================================
new_pairs = [
    {
        'stt': 13,
        'pair_name': "Hỗ trợ kỹ thuật\nvs\nCL dịch vụ/mạng",
        'label_a': "8 – Hỗ trợ kỹ thuật",
        'label_b': "9 – CL dịch vụ và CL mạng",
        'situation': (
            "KH gọi báo Internet chậm hoặc không vào được mạng và nhờ hỗ trợ\n"
            "→ Vừa phản ánh chất lượng (label 9) vừa yêu cầu hỗ trợ kỹ thuật (label 8)\n"
            "→ Đây là cặp co-occur CAO NHẤT toàn dataset (249 lần)"
        ),
        'root_cause': (
            "Label 8 mô tả 'tiền xử lý dịch vụ BRCĐ'\n"
            "Label 9 mô tả 'tốc độ Internet không đúng cam kết'\n"
            "→ Khi KH phản ánh vấn đề kỹ thuật, thường VỪA phản ánh VỪA cần hỗ trợ\n"
            "→ 26.4% mẫu Hỗ trợ KT đi kèm CL dịch vụ/mạng"
        ),
        'rule': (
            "• Label 8: KH YÊU CẦU HƯỚNG DẪN hoặc HỖ TRỢ CỤ THỂ\n"
            "  Dấu hiệu: hỏi cách làm, nhờ cấu hình, đổi mật khẩu,\n"
            "  cấp tài khoản, cập nhật chữ ký số\n\n"
            "• Label 9: KH MÔ TẢ TRIỆU CHỨNG không tốt của dịch vụ\n"
            "  Dấu hiệu: chậm, yếu, không ổn định, mất sóng,\n"
            "  không gọi/nhắn tin được\n\n"
            "• Nếu KH vừa phản ánh VỪA nhờ hỗ trợ → gán cả 8 + 9\n"
            "• Nếu KH chỉ hỏi cách dùng dịch vụ (không phàn nàn) → chỉ label 8"
        ),
        'example_a': (
            '"Cho tôi hỏi cách đổi mật khẩu\n wifi modem VNPT"\n'
            '→ Yêu cầu hướng dẫn cụ thể,\n không phàn nàn → Label 8'
        ),
        'example_b': (
            '"Mạng nhà tôi mấy hôm nay chập chờn,\n xem phim cứ bị giật liên tục"\n'
            '→ Mô tả triệu chứng không tốt → Label 9'
        ),
        'severity': "🔴 Nghiêm trọng",
        'status': "Hợp lệ: [8]↔[9]",
        'co_occur': 249,
        'f1_a': 0.47,
        'f1_b': 0.64,
    },
    {
        'stt': 14,
        'pair_name': "Tra cứu SPDV\nvs\nGia hạn",
        'label_a': "1 – Tra cứu thông tin SPDV",
        'label_b': "9 – Gia hạn",
        'situation': (
            "KH hỏi thông tin gói cước đang dùng, hạn sử dụng\n"
            "→ Rồi yêu cầu gia hạn trong cùng cuộc gọi\n"
            "→ Co-occur 203 lần (top 3 toàn dataset)"
        ),
        'root_cause': (
            "Label 1 mô tả 'ưu đãi còn bao nhiêu, ngày hết hạn gói cước'\n"
            "Label 4 mô tả 'gia hạn gói cước di động trả trước'\n"
            "→ KH tra cứu ngày hết hạn → phát sinh nhu cầu gia hạn\n"
            "→ Hai hành động nối tiếp nhau, khó gán tách rời"
        ),
        'rule': (
            "• Label 1: KH CHỈ HỎI THÔNG TIN, chưa có hành động\n"
            "  Dấu hiệu: 'gói tôi là gì?', 'còn bao nhiêu GB?',\n"
            "  'hết hạn ngày mấy?', không đề cập gia hạn\n\n"
            "• Label 4: KH MUỐN GIA HẠN rõ ràng\n"
            "  Dấu hiệu: 'gia hạn', 'đăng ký tiếp', 'dùng thêm tháng nữa'\n\n"
            "• Nếu KH tra cứu RỒI gia hạn → gán cả 1 + 4\n"
            "• Nếu KH chỉ hỏi thông tin → chỉ label 1"
        ),
        'example_a': (
            '"Số điện thoại tôi đang dùng gói gì,\n còn bao nhiêu data?"\n'
            '→ Chỉ hỏi thông tin → Label 1'
        ),
        'example_b': (
            '"Gói V30N của tôi sắp hết hạn,\n cho tôi gia hạn thêm 1 tháng"\n'
            '→ Gia hạn rõ ràng → Label 4'
        ),
        'severity': "🔴 Nghiêm trọng",
        'status': "Hợp lệ: [1]↔[4]",
        'co_occur': 203,
        'f1_a': 0.60,
        'f1_b': 0.65,
    },
    {
        'stt': 15,
        'pair_name': "CL phục vụ\nvs\nCL dịch vụ/mạng",
        'label_a': "7 – Phản ánh CL phục vụ",
        'label_b': "9 – Phản ánh CL dịch vụ/mạng",
        'situation': (
            "KH phàn nàn dịch vụ kém VÀ thái độ nhân viên xử lý cũng kém\n"
            "→ Co-occur 117 lần, 18.9% mẫu CL phục vụ\n"
            "→ Cả hai F1 đều thấp (0.49 và 0.64)"
        ),
        'root_cause': (
            "Label 7 mô tả 'không hài lòng về nhân viên'\n"
            "Label 9 mô tả 'dịch vụ chậm, không ổn định'\n"
            "→ KH thường phàn nàn kỹ thuật TRƯỚC,\n"
            "  rồi phàn nàn THÊM về thái độ nhân viên xử lý\n"
            "→ Từ 'phản ánh' xuất hiện ở cả hai label"
        ),
        'rule': (
            "• Label 7: phàn nàn về CON NGƯỜI (nhân viên, tổng đài viên)\n"
            "  Dấu hiệu: 'thái độ', 'ngắt cuộc gọi', 'không tôn trọng',\n"
            "  'không giải quyết', 'chờ lâu', 'nhân viên', 'tổng đài viên'\n\n"
            "• Label 9: phàn nàn về KỸ THUẬT (dịch vụ, mạng)\n"
            "  Dấu hiệu: 'chậm', 'mất sóng', 'không gọi được',\n"
            "  'Internet yếu', 'MyTV lỗi'\n\n"
            "• Nếu KH phàn nàn cả nhân viên LẪN dịch vụ → gán cả 7 + 9"
        ),
        'example_a': (
            '"Gọi lên tổng đài mấy lần rồi,\n nhân viên cứ hẹn mà không giải quyết"\n'
            '→ Phàn nàn thái độ nhân viên → Label 7'
        ),
        'example_b': (
            '"Internet nhà tôi chập chờn mấy ngày rồi,\n tốc độ không đúng gói đăng ký"\n'
            '→ Phàn nàn chất lượng dịch vụ → Label 9'
        ),
        'severity': "🔴 Nghiêm trọng",
        'status': "Hợp lệ: [7]↔[9]",
        'co_occur': 117,
        'f1_a': 0.49,
        'f1_b': 0.64,
    },
    {
        'stt': 16,
        'pair_name': "Tra cứu SPDV\nvs\nCL dịch vụ/mạng",
        'label_a': "1 – Tra cứu thông tin SPDV",
        'label_b': "9 – Phản ánh CL dịch vụ/mạng",
        'situation': (
            "KH gọi phản ánh dịch vụ kém, trong quá trình xử lý\n"
            "nhân viên tra cứu thông tin thuê bao cho KH\n"
            "→ Co-occur 146 lần"
        ),
        'root_cause': (
            "Khi xử lý phản ánh, TVV thường tra cứu thông tin thuê bao (gói cước, hạn sử dụng)\n"
            "→ Hành động tra cứu là BỔ TRỢ cho việc giải quyết phản ánh\n"
            "→ Annotator đôi khi gán thêm label tra cứu, đôi khi không"
        ),
        'rule': (
            "• Label 1: KH CHỦ ĐỘNG hỏi thông tin\n"
            "  Dấu hiệu: KH là người đặt câu hỏi về gói cước\n\n"
            "• Label 9: KH PHẢN ÁNH vấn đề dịch vụ\n"
            "  Dấu hiệu: KH mô tả triệu chứng lỗi\n\n"
            "• Chỉ gán label 1 khi KH CHỦ ĐỘNG yêu cầu tra cứu\n"
            "• KHÔNG gán label 1 nếu TVV tự tra cứu để xử lý phản ánh"
        ),
        'example_a': (
            '"Cho tôi kiểm tra gói cước tôi đang dùng\n và còn bao nhiêu ưu đãi"\n'
            '→ KH chủ động hỏi → Label 1'
        ),
        'example_b': (
            '"Mạng nhà tôi chậm lắm, kiểm tra\n giúp tôi xem có lỗi gì không"\n'
            '→ Phản ánh chất lượng → Label 9\n (TVV tra cứu là hành động phụ trợ)'
        ),
        'severity': "🟠 Trung bình",
        'status': "Hợp lệ: [1]↔[9]",
        'co_occur': 146,
        'f1_a': 0.60,
        'f1_b': 0.64,
    },
    {
        'stt': 17,
        'pair_name': "CL dịch vụ/mạng\nvs\nCước phí",
        'label_a': "9 – Phản ánh CL dịch vụ/mạng",
        'label_b': "10 – Phản ánh về cước",
        'situation': (
            "KH phản ánh dịch vụ kém VÀ bị trừ cước không hợp lý\n"
            "→ Co-occur 123 lần, 17.0% mẫu Cước phí\n"
            "VD: 'Internet chậm mà vẫn tính cước đầy đủ'"
        ),
        'root_cause': (
            "KH cho rằng dịch vụ không đạt chất lượng cam kết\n"
            "→ Yêu cầu bồi hoàn hoặc giảm cước\n"
            "→ Vừa phản ánh chất lượng vừa phản ánh cước\n"
            "→ Hai label này thường đi đôi khi KH không hài lòng"
        ),
        'rule': (
            "• Label 9: phàn nàn về CHẤT LƯỢNG dịch vụ/mạng\n"
            "  Dấu hiệu: mô tả triệu chứng kỹ thuật\n\n"
            "• Label 10: phàn nàn về TIỀN CƯỚC\n"
            "  Dấu hiệu: 'trừ tiền', 'cước cao', 'tính sai cước',\n"
            "  'đã nạp tiền mà bị khóa'\n\n"
            "• Nếu KH phản ánh CL dịch vụ VÀ đề cập cước → gán cả 9 + 10\n"
            "• Nếu KH chỉ phàn nàn cước mà không mô tả lỗi dịch vụ → chỉ 10"
        ),
        'example_a': (
            '"Internet chạy chậm quá, không xem\n được phim, tốc độ không đúng gói"\n'
            '→ Phản ánh chất lượng dịch vụ → Label 9'
        ),
        'example_b': (
            '"Tháng này tôi bị trừ thêm 50 nghìn\n mà không biết lý do gì"\n'
            '→ Phản ánh cước → Label 10'
        ),
        'severity': "🟠 Trung bình",
        'status': "Hợp lệ: [9]↔[10]",
        'co_occur': 123,
        'f1_a': 0.64,
        'f1_b': 0.60,
    },
    {
        'stt': 18,
        'pair_name': "Tra cứu SPDV\nvs\nThay đổi TT",
        'label_a': "1 – Tra cứu thông tin SPDV",
        'label_b': "2 – Thay đổi TT KH/thuê bao/gói cước",
        'situation': (
            "KH tra cứu thông tin gói cước hiện tại → muốn thay đổi\n"
            "→ Co-occur 118 lần, 12.7% mẫu Thay đổi TT\n"
            "VD: 'Tôi đang dùng gói gì? Cho tôi đổi sang gói khác'"
        ),
        'root_cause': (
            "Label 1 mô tả tra cứu gói cước/dịch vụ\n"
            "Label 2 mô tả thay đổi gói cước, nâng/hạ gói\n"
            "→ KH tra cứu TRƯỚC rồi thay đổi SAU\n"
            "→ Nhất là sau khi label 8 (đổi gói) gộp vào label 2"
        ),
        'rule': (
            "• Label 1: KH chỉ hỏi thông tin, chưa có hành động\n\n"
            "• Label 2: KH yêu cầu THAY ĐỔI (thông tin cá nhân, gói cước,\n"
            "  hình thức thanh toán, nâng/hạ gói)\n"
            "  Dấu hiệu: 'đổi sang', 'nâng lên', 'hạ xuống',\n"
            "  'thay đổi địa chỉ', 'chuyển hình thức thanh toán'\n\n"
            "• Nếu KH tra cứu RỒI yêu cầu thay đổi → gán cả 1 + 2\n"
            "• Nếu KH yêu cầu thay đổi trực tiếp (không hỏi trước) → chỉ 2"
        ),
        'example_a': (
            '"Cho tôi kiểm tra gói cước tôi\n đang dùng hiện tại là gì"\n'
            '→ Chỉ tra cứu → Label 1'
        ),
        'example_b': (
            '"Tôi muốn đổi hình thức thanh toán\n từ thu tại nhà sang trực tuyến"\n'
            '→ Yêu cầu thay đổi cụ thể → Label 2'
        ),
        'severity': "🟠 Trung bình",
        'status': "Hợp lệ: [1]↔[2]",
        'co_occur': 118,
        'f1_a': 0.60,
        'f1_b': 0.67,
    },
    {
        'stt': 19,
        'pair_name': "CL phục vụ\nvs\nCước phí",
        'label_a': "7 – Phản ánh CL phục vụ",
        'label_b': "10 – Phản ánh về cước",
        'situation': (
            "KH phàn nàn bị tính cước sai VÀ phàn nàn luôn nhân viên\n"
            "không giải quyết thỏa đáng\n"
            "→ Co-occur 78 lần, 12.6% mẫu CL phục vụ"
        ),
        'root_cause': (
            "KH gọi phản ánh cước → nhân viên xử lý không tốt\n"
            "→ Phàn nàn cả cước LẪN thái độ phục vụ\n"
            "→ Label 7 (CL phục vụ) thường là phản ánh THỨ PHÁT"
        ),
        'rule': (
            "• Label 10: vấn đề GỐC là về cước phí\n\n"
            "• Label 7: vấn đề PHỤ về thái độ nhân viên\n"
            "  Phân biệt: xem KH phàn nàn NỘI DUNG (cước sai)\n"
            "  hay phàn nàn CÁCH XỬ LÝ (nhân viên kém)\n\n"
            "• Chỉ gán label 7 khi KH TRỰC TIẾP đề cập đến\n"
            "  nhân viên/tổng đài viên/cách phục vụ\n"
            "• Không gán label 7 chỉ vì KH tỏ ra bực tức về cước"
        ),
        'example_a': (
            '"Gọi lên phản ánh cước sai mà nhân viên\n cứ đùn đẩy, không ai giải quyết"\n'
            '→ Phàn nàn nhân viên → Label 7 + 10'
        ),
        'example_b': (
            '"Tôi bị trừ tiền vô lý, kiểm tra\n giúp tôi tại sao bị trừ"\n'
            '→ Chỉ phàn nàn cước → Label 10'
        ),
        'severity': "🟠 Trung bình",
        'status': "Hợp lệ: [7]↔[10]",
        'co_occur': 78,
        'f1_a': 0.49,
        'f1_b': 0.60,
    },
    {
        'stt': 20,
        'pair_name': "CL phục vụ\nvs\nBáo hỏng dịch vụ",
        'label_a': "7 – Phản ánh CL phục vụ",
        'label_b': "11 – Báo hỏng dịch vụ",
        'situation': (
            "KH báo hỏng dịch vụ, yêu cầu xử lý nhưng nhân viên\n"
            "xử lý chậm hoặc thái độ kém\n"
            "→ Co-occur 71 lần, 11.5% mẫu CL phục vụ"
        ),
        'root_cause': (
            "KH báo hỏng → chờ lâu không ai sửa → phàn nàn phục vụ\n"
            "→ Label 7 là phản ánh THỨ PHÁT khi label 11 không được giải quyết\n"
            "→ Annotator đôi khi chỉ gán 1 trong 2"
        ),
        'rule': (
            "• Label 11: KH THÔNG BÁO dịch vụ bị hỏng/mất\n"
            "  Dấu hiệu: 'mất kết nối', 'modem không hoạt động',\n"
            "  'MyTV không xem được', 'đứt cáp'\n\n"
            "• Label 7: KH PHÀN NÀN về cách xử lý của nhân viên\n\n"
            "• Nếu KH báo hỏng VÀ phàn nàn nhân viên → gán cả 7 + 11\n"
            "• Nếu KH chỉ báo hỏng, không đề cập nhân viên → chỉ 11"
        ),
        'example_a': (
            '"Báo hỏng mấy ngày rồi mà chẳng ai\n xuống sửa, gọi lên thì bảo chờ"\n'
            '→ Báo hỏng + phàn nàn phục vụ → Label 7 + 11'
        ),
        'example_b': (
            '"Internet nhà tôi mất từ sáng,\n modem không lên đèn, nhờ kiểm tra"\n'
            '→ Chỉ báo hỏng → Label 11'
        ),
        'severity': "🟠 Trung bình",
        'status': "Hợp lệ: [7]↔[11]",
        'co_occur': 71,
        'f1_a': 0.49,
        'f1_b': 0.73,
    },
]

# Write new pairs
for i, pair in enumerate(new_pairs):
    row_num = 16 + i  # Rows 16-23
    fill = fill_light if (row_num % 2 == 0) else fill_white

    values = {
        'A': pair['stt'],
        'B': pair['pair_name'],
        'C': pair['label_a'],
        'D': pair['label_b'],
        'E': pair['situation'],
        'F': pair['root_cause'],
        'G': pair['rule'],
        'H': pair['example_a'],
        'I': pair['example_b'],
        'J': pair['severity'],
        'K': pair['status'],
        'L': pair['co_occur'],
        'M': pair['f1_a'],
        'N': pair['f1_b'],
    }

    for col_letter, value in values.items():
        cell = ws[f'{col_letter}{row_num}']
        cell.value = value
        cell.font = data_font_bold if col_letter == 'A' else data_font
        cell.alignment = center_align if col_letter in ('A', 'J', 'L', 'M', 'N') else wrap_align
        cell.fill = fill
        cell.border = thin_border

    ws.row_dimensions[row_num].height = 120

# ============================================================================
# 3. ADD MULTI-LABEL CHAIN ANALYSIS (rows 25-30)
# ============================================================================
chain_start = 25

# Section title
ws.merge_cells(f'A{chain_start}:N{chain_start}')
cell = ws[f'A{chain_start}']
cell.value = "PHÂN TÍCH CHUỖI MULTI-LABEL (3+ labels thường xuất hiện cùng nhau)"
cell.font = title_font
cell.fill = PatternFill(start_color='548235', end_color='548235', fill_type='solid')
cell.alignment = Alignment(horizontal='center', vertical='center')
ws.row_dimensions[chain_start].height = 31.5

# Chain headers
chain_headers_row = chain_start + 1
chain_headers = {
    'A': 'STT',
    'B': 'Tên chuỗi',
    'C': 'Labels trong chuỗi',
    'D': 'Co-occur giữa các cặp',
    'F': 'Nguyên nhân',
    'G': 'Quy tắc gán nhãn',
    'H': 'F1 scores',
}

# Write headers first, then merge
for col_letter, header_text in chain_headers.items():
    cell = ws[f'{col_letter}{chain_headers_row}']
    cell.value = header_text
    cell.font = Font(name='Arial', size=9, bold=True, color='FFFFFF')
    cell.fill = PatternFill(start_color='548235', end_color='548235', fill_type='solid')
    cell.alignment = center_align
    cell.border = thin_border

# Style the cells that will be merged (E, I)
for col_letter in ['E', 'I']:
    cell = ws[f'{col_letter}{chain_headers_row}']
    cell.font = Font(name='Arial', size=9, bold=True, color='FFFFFF')
    cell.fill = PatternFill(start_color='548235', end_color='548235', fill_type='solid')
    cell.alignment = center_align
    cell.border = thin_border

ws.merge_cells(f'D{chain_headers_row}:E{chain_headers_row}')
ws.merge_cells(f'H{chain_headers_row}:I{chain_headers_row}')

ws.row_dimensions[chain_headers_row].height = 30

# Chain 1: Sự cố kỹ thuật
chain1_row = chain_start + 2
ws.merge_cells(f'D{chain1_row}:E{chain1_row}')
ws.merge_cells(f'H{chain1_row}:I{chain1_row}')
chain1_data = {
    'A': 'A',
    'B': "Chuỗi sự cố\nkỹ thuật",
    'C': "[8] Hỗ trợ KT\n↔ [9] CL dịch vụ/mạng\n↔ [11] Báo hỏng",
    'D': (
        "[8]↔[9]: 249 lần\n"
        "[9]↔[11]: 181 lần\n"
        "[8]↔[11]: 136 lần\n"
        "Bộ 3 cùng lúc: ~80-100 lần"
    ),
    'F': (
        "KH gặp sự cố → báo hỏng (11)\n"
        "→ Mô tả triệu chứng (9)\n"
        "→ Nhờ hỗ trợ kỹ thuật (8)\n\n"
        "Ba hành động này là 3 giai đoạn\n"
        "của CÙNG MỘT VẤN ĐỀ"
    ),
    'G': (
        "QUY TẮC ƯU TIÊN:\n\n"
        "1. Nếu dịch vụ MẤT HOÀN TOÀN → gán [11] Báo hỏng\n"
        "   + Nếu mô tả triệu chứng → thêm [9]\n"
        "   + Nếu nhờ hướng dẫn/hỗ trợ → thêm [8]\n\n"
        "2. Nếu dịch vụ CHẬM/YẾU (vẫn có) → gán [9] CL dịch vụ\n"
        "   + Nếu nhờ hướng dẫn sửa → thêm [8]\n\n"
        "3. Nếu chỉ hỏi CÁCH SỬ DỤNG (không phàn nàn) → chỉ [8]"
    ),
    'H': (
        "[8] Hỗ trợ KT: F1=0.47\n"
        "[9] CL dịch vụ/mạng: F1=0.64\n"
        "[11] Báo hỏng: F1=0.73\n\n"
        "→ Label [8] tệ nhất vì\n"
        "gần như luôn đi kèm [9] hoặc [11]"
    ),
}
for col_letter, value in chain1_data.items():
    cell = ws[f'{col_letter}{chain1_row}']
    cell.value = value
    cell.font = data_font
    cell.alignment = wrap_align
    cell.fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
    cell.border = thin_border
ws.row_dimensions[chain1_row].height = 180

# Chain 2: Nhu cầu dịch vụ
chain2_row = chain_start + 3
ws.merge_cells(f'D{chain2_row}:E{chain2_row}')
ws.merge_cells(f'H{chain2_row}:I{chain2_row}')
chain2_data = {
    'A': 'B',
    'B': "Chuỗi nhu cầu\ndịch vụ",
    'C': "[1] Tra cứu SPDV\n↔ [3] Đăng ký mới\n↔ [4] Gia hạn",
    'D': (
        "[1]↔[3]: 235 lần\n"
        "[1]↔[4]: 203 lần\n"
        "[3]↔[4]: 150 lần\n"
        "Bộ 3 cùng lúc: ~60-80 lần"
    ),
    'F': (
        "KH tra cứu thông tin (1)\n"
        "→ Phát sinh nhu cầu đăng ký (3)\n"
        "  hoặc gia hạn (4)\n\n"
        "Ba hành động này là CHUỖI HÀNH ĐỘNG:\n"
        "Tìm hiểu → Quyết định → Thực hiện"
    ),
    'G': (
        "QUY TẮC GÁN NHÃN:\n\n"
        "1. Gán THEO HÀNH ĐỘNG CUỐI CÙNG của KH:\n"
        "   - KH kết thúc bằng tra cứu → chỉ [1]\n"
        "   - KH kết thúc bằng đăng ký → [1] + [3]\n"
        "   - KH kết thúc bằng gia hạn → [1] + [4]\n\n"
        "2. KHÔNG gán [3] + [4] cùng lúc\n"
        "   trừ khi KH đăng ký dịch vụ MỚI\n"
        "   VÀ gia hạn dịch vụ KHÁC trong cùng cuộc gọi\n\n"
        "3. Chỉ gán [1] khi KH CHỦ ĐỘNG hỏi thông tin"
    ),
    'H': (
        "[1] Tra cứu SPDV: F1=0.60\n"
        "[3] Đăng ký mới: F1=0.47\n"
        "[4] Gia hạn: F1=0.65\n\n"
        "→ Label [3] tệ nhất vì\n"
        "ranh giới với [4] rất mờ"
    ),
}
for col_letter, value in chain2_data.items():
    cell = ws[f'{col_letter}{chain2_row}']
    cell.value = value
    cell.font = data_font
    cell.alignment = wrap_align
    cell.fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')
    cell.border = thin_border
ws.row_dimensions[chain2_row].height = 180

# ============================================================================
# Save
# ============================================================================
output_file = 'label_ambiguity_v3.xlsx'
wb.save(output_file)
print(f"Saved to {output_file}")
print("Done!")
