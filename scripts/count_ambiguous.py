"""Count ambiguous samples in training data."""
import pandas as pd
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

df = pd.read_excel('data/DataClean_Combined_grouped.xlsx')

def parse_labels(labels_str):
    if pd.isna(labels_str):
        return set()
    return set(l.strip() for l in labels_str.split(' | '))

df['label_set'] = df['Labels'].apply(parse_labels)

AMBIGUOUS_PAIRS = [
    ('Khách hàng phản ánh về chất lượng dịch vụ', 'Khách hàng báo hỏng dịch vụ'),
    ('Khách hàng phản ánh về chất lượng dịch vụ', 'Khách hàng phản ánh về chất lượng mạng'),
    ('Khách hàng tra cứu thông tin sản phẩm dịch vụ chung', 'Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao'),
    ('Khách hàng tra cứu thông tin sản phẩm dịch vụ chung', 'Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới'),
    ('Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới', 'Khách hàng có nhu cầu gia hạn'),
    ('Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới', 'Khách hàng yêu cầu thay đổi gói cước, gói dịch vụ'),
    ('Khách hàng phản ánh về cước', 'Khách hàng phản ánh về hóa đơn'),
    ('Khách hàng phản ánh về cước', 'Khách hàng có nhu cầu khôi phục dịch vụ'),
    ('Khách hàng yêu cầu hỗ trợ kỹ thuật', 'Khách hàng báo hỏng dịch vụ'),
    ('Khách hàng có nhu cầu tạm dừng', 'Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ'),
    ('Khách hàng muốn tra cứu chương trình Vinaphone Plus', 'Khách hàng muốn đổi điểm lấy gói cước/dịch vụ/quà tặng'),
    ('Khách hàng có nhu cầu về dịch vụ chuyển vùng quốc tế', 'Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới'),
]

PAIR_NAMES = [
    'CL dich vu vs Bao hong', 'CL dich vu vs CL mang', 'SPDV chung vs SPDV thue bao',
    'SPDV chung vs Dang ky moi', 'Dang ky moi vs Gia han', 'Dang ky moi vs Thay doi goi',
    'Phan anh cuoc vs Hoa don', 'Phan anh cuoc vs Khoi phuc DV', 'Ho tro KT vs Bao hong',
    'Tam dung vs Cat huy', 'Vinaphone Plus vs Doi diem', 'CVQT vs Dang ky moi',
]

ambiguous_indices = set()
pair_counts = {}
for i, (la, lb) in enumerate(AMBIGUOUS_PAIRS):
    indices = [idx for idx, ls in enumerate(df['label_set']) if la in ls and lb in ls]
    pair_counts[i+1] = len(indices)
    ambiguous_indices.update(indices)

print('=== SO MAU NHAP NHANG THEO TUNG CAP ===')
for i, name in enumerate(PAIR_NAMES):
    print(f'  STT {i+1:2d}: {name:35s} -> {pair_counts[i+1]:4d} mau')

print(f'\n  Tong mau nhap nhang (unique): {len(ambiguous_indices)}')
print(f'  Tong mau data: {len(df)}')
print(f'  Ty le: {len(ambiguous_indices)/len(df)*100:.1f}%')

avg_tokens = 400
total_tokens = len(ambiguous_indices) * avg_tokens * 2
cost = total_tokens * 2.5 / 1_000_000 + total_tokens * 10 / 1_000_000
print(f'\n=== UOC TINH CHI PHI GPT-4o ===')
print(f'  So mau can xu ly: {len(ambiguous_indices)}')
print(f'  Uoc tinh tokens: ~{total_tokens:,}')
print(f'  Chi phi uoc tinh: ~${cost:.2f} USD')
