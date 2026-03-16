"""
Deep Analysis V2: Exhaustive root-cause analysis for 5 weak labels
L1 (F1=0.46), L2 (F1=0.40), L3 (F1=0.36), L8 (F1=0.50), L9 (F1=0.46)
"""
import sys, io, os, re, unicodedata
from collections import Counter, defaultdict
from itertools import combinations

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np

# ── Config ──────────────────────────────────────────────────────────────
DATA_PATH = "data/DataClean_Combined_FINAL_relabeled.xlsx"

LABEL_MAP = {
    "Khách hàng tra cứu thông tin thẻ cào": 0,
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung": 1,
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới": 3,
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao": 2,
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước": 4,
    "Khách hàng có nhu cầu gia hạn": 5,
    "Khách hàng có nhu cầu khôi phục dịch vụ": 6,
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ": 7,
    "Khách hàng phản ánh về chất lượng phục vụ": 8,
    "Khách hàng phản ánh về chất lượng dịch vụ": 9,
    "Khách hàng phản ánh về chất lượng mạng": 10,
    "Khách hàng phản ánh về cước": 11,
    "Khách hàng yêu cầu hỗ trợ kỹ thuật": 12,
    "Khách hàng báo hỏng dịch vụ": 13,
}

LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
SHORT_NAMES = {
    0: "L0:ThẻCào", 1: "L1:TTSP_Chung", 2: "L2:TTSP_ThuêBao",
    3: "L3:ĐăngKý", 4: "L4:ThayĐổi", 5: "L5:GiaHạn",
    6: "L6:KhôiPhục", 7: "L7:CắtHủy", 8: "L8:CLPhụcVụ",
    9: "L9:CLDịchVụ", 10: "L10:CLMạng", 11: "L11:Cước",
    12: "L12:HỗTrợKT", 13: "L13:BáoHỏng",
}

WEAK_LABELS = [1, 2, 3, 8, 9]

# ── Helpers ─────────────────────────────────────────────────────────────
def nfc(text):
    if pd.isna(text):
        return ""
    return unicodedata.normalize('NFC', str(text))

def extract_lines(chat, role_prefix):
    """Extract text from specific role lines."""
    lines = []
    for line in str(chat).split('\n'):
        line = line.strip()
        if line.startswith(role_prefix):
            content = line[len(role_prefix):].strip()
            if content:
                lines.append(content)
    return lines

def get_customer_text(chat):
    """Get all customer text concatenated."""
    lines = extract_lines(chat, '[Khách]:')
    if not lines:
        lines = extract_lines(chat, '[Khách hàng]:')
    return ' '.join(lines)

def get_bot_text(chat):
    return ' '.join(extract_lines(chat, '[Bot]:'))

def get_advisor_text(chat):
    lines = extract_lines(chat, '[Tư vấn viên]:')
    if not lines:
        lines = extract_lines(chat, '[TVV]:')
    return ' '.join(lines)

def parse_labels(label_str):
    """Parse pipe-separated labels into set of label IDs."""
    if pd.isna(label_str):
        return set()
    ids = set()
    for part in str(label_str).split('|'):
        part = part.strip()
        if part in LABEL_MAP:
            ids.add(LABEL_MAP[part])
    return ids

def word_count(text):
    return len(text.split()) if text.strip() else 0

def get_bigrams(text):
    words = text.lower().split()
    return [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]

def jaccard(set1, set2):
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def trunc(text, n=200):
    text = text.replace('\n', ' ').strip()
    return text[:n] + "..." if len(text) > n else text

def print_separator(title):
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")

def print_subsection(title):
    print(f"\n--- {title} ---")

def labels_str(label_set):
    return ", ".join(SHORT_NAMES.get(l, str(l)) for l in sorted(label_set))

def print_samples(samples, max_n=5):
    for i, s in enumerate(samples[:max_n]):
        print(f"  [{i+1}] Labels: {labels_str(s['labels'])}")
        print(f"      Customer: {trunc(s['customer_text'])}")
        if 'note' in s:
            print(f"      Note: {s['note']}")

# ── Load Data ───────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_excel(DATA_PATH)
df['Chat History'] = df['Chat History'].apply(nfc)
df['Labels'] = df['Labels'].apply(nfc)
df['label_set'] = df['Labels'].apply(parse_labels)
df['customer_text'] = df['Chat History'].apply(get_customer_text)
df['bot_text'] = df['Chat History'].apply(get_bot_text)
df['advisor_text'] = df['Chat History'].apply(get_advisor_text)
df['cust_words'] = df['customer_text'].apply(word_count)
df['bot_words'] = df['bot_text'].apply(word_count)
df['advisor_words'] = df['advisor_text'].apply(word_count)
df['total_words'] = df['cust_words'] + df['bot_words'] + df['advisor_words']
df['n_labels'] = df['label_set'].apply(len)

# Create binary columns per label
for lid in range(14):
    df[f'has_L{lid}'] = df['label_set'].apply(lambda s, l=lid: l in s)

print(f"Loaded {len(df)} rows.\n")

# ── Label distribution ──────────────────────────────────────────────────
print_separator("LABEL DISTRIBUTION OVERVIEW")
for lid in range(14):
    count = df[f'has_L{lid}'].sum()
    pct = count / len(df) * 100
    weak = " *** WEAK" if lid in WEAK_LABELS else ""
    print(f"  {SHORT_NAMES[lid]:20s}: {count:5d} ({pct:5.1f}%){weak}")

# ═════════════════════════════════════════════════════════════════════════
# SECTION A: DATA QUALITY ISSUES
# ═════════════════════════════════════════════════════════════════════════
print_separator("A. DATA QUALITY ISSUES")

# ── A1: Duplicate conversations with different labels ───────────────────
print_subsection("A1: Duplicate conversations with DIFFERENT labels")
# Normalize for comparison
df['chat_norm'] = df['Chat History'].str.lower().str.strip()
dup_groups = df.groupby('chat_norm').filter(lambda g: g['Labels'].nunique() > 1)
dup_chat_groups = dup_groups.groupby('chat_norm')
n_dup_groups = dup_chat_groups.ngroups
n_dup_rows = len(dup_groups)
print(f"  Found {n_dup_groups} unique conversations appearing with DIFFERENT labels ({n_dup_rows} total rows)")

if n_dup_groups > 0:
    count = 0
    for chat_key, group in dup_chat_groups:
        if count >= 5:
            break
        cust = get_customer_text(group.iloc[0]['Chat History'])
        print(f"\n  DUP GROUP {count+1} ({len(group)} copies):")
        for _, row in group.iterrows():
            print(f"    Labels: {labels_str(row['label_set'])}")
        print(f"    Customer: {trunc(cust)}")
        # Check if weak labels involved
        all_labels = set()
        for _, row in group.iterrows():
            all_labels |= row['label_set']
        weak_involved = all_labels & set(WEAK_LABELS)
        if weak_involved:
            print(f"    ** Involves weak labels: {labels_str(weak_involved)}")
        count += 1

    # Count how many involve weak labels
    weak_dup_count = 0
    for _, group in dup_chat_groups:
        all_labels = set()
        for _, row in group.iterrows():
            all_labels |= row['label_set']
        if all_labels & set(WEAK_LABELS):
            weak_dup_count += 1
    print(f"\n  Of {n_dup_groups} dup groups, {weak_dup_count} involve weak labels")

# ── A2: Very short customer text ────────────────────────────────────────
print_subsection("A2: Very short customer text (< 10 words)")
short = df[df['cust_words'] < 10]
print(f"  Count: {len(short)} / {len(df)} ({len(short)/len(df)*100:.1f}%)")
# Per weak label
for lid in WEAK_LABELS:
    label_df = df[df[f'has_L{lid}']]
    label_short = label_df[label_df['cust_words'] < 10]
    print(f"  {SHORT_NAMES[lid]}: {len(label_short)}/{len(label_df)} short ({len(label_short)/max(1,len(label_df))*100:.1f}%)")

samples = []
for _, row in short[short['label_set'].apply(lambda s: bool(s & set(WEAK_LABELS)))].head(5).iterrows():
    samples.append({'labels': row['label_set'], 'customer_text': row['customer_text']})
print_samples(samples)

# ── A3: Empty customer text ─────────────────────────────────────────────
print_subsection("A3: Empty customer text")
empty = df[df['cust_words'] == 0]
print(f"  Count: {len(empty)} / {len(df)} ({len(empty)/len(df)*100:.1f}%)")
for lid in WEAK_LABELS:
    label_df = df[df[f'has_L{lid}']]
    label_empty = label_df[label_df['cust_words'] == 0]
    print(f"  {SHORT_NAMES[lid]}: {len(label_empty)}/{len(label_df)} empty ({len(label_empty)/max(1,len(label_df))*100:.1f}%)")

# ── A4: Bot-only conversations ──────────────────────────────────────────
print_subsection("A4: Bot-only conversations (no customer, no advisor)")
bot_only = df[(df['cust_words'] == 0) & (df['advisor_words'] == 0)]
print(f"  Count: {len(bot_only)} / {len(df)} ({len(bot_only)/len(df)*100:.1f}%)")
for lid in WEAK_LABELS:
    label_df = df[df[f'has_L{lid}']]
    label_bot = label_df[(label_df['cust_words'] == 0) & (label_df['advisor_words'] == 0)]
    print(f"  {SHORT_NAMES[lid]}: {len(label_bot)}/{len(label_df)}")

# ── A5: Customer text is just button clicks ─────────────────────────────
print_subsection("A5: Customer text is just bot menu button clicks")
BOT_MENU_PHRASES = [
    "đăng ký và gia hạn gói di động",
    "thông tin sản phẩm dịch vụ",
    "tra cứu thông tin thuê bao",
    "đăng ký gói cước",
    "gia hạn gói cước",
    "kiểm tra thông tin",
    "hỗ trợ kỹ thuật",
    "phản ánh chất lượng",
    "báo hỏng",
    "cắt hủy dịch vụ",
    "đổi gói cước",
    "nạp tiền",
    "thay đổi thông tin",
    "khôi phục dịch vụ",
    "thanh lý dịch vụ",
    "tra cứu cước",
    "chuyển đổi gói",
    "chuyển vùng",
    "đăng ký mới",
    "lắp đặt mới",
    "internet cáp quang",
    "di động trả trước",
    "di động trả sau",
    "truyền hình",
    "homephone",
    "vinaphone",
]

def is_button_click_only(customer_text):
    """Check if ALL customer lines are just short menu selections."""
    if not customer_text.strip():
        return False
    lines = customer_text.strip().split()
    # If very short and matches menu patterns
    text_lower = customer_text.lower().strip()
    # Check each customer utterance individually
    # Reconstruct from original - but we have concatenated text
    # Heuristic: if total words < 15 and text matches known menu phrases
    if word_count(customer_text) > 20:
        return False
    for phrase in BOT_MENU_PHRASES:
        if phrase in text_lower:
            return True
    return False

button_clicks = df[df['customer_text'].apply(is_button_click_only)]
print(f"  Conversations where customer text matches menu buttons: {len(button_clicks)} ({len(button_clicks)/len(df)*100:.1f}%)")
for lid in WEAK_LABELS:
    label_df = df[df[f'has_L{lid}']]
    label_btn = label_df[label_df['customer_text'].apply(is_button_click_only)]
    print(f"  {SHORT_NAMES[lid]}: {len(label_btn)}/{len(label_df)} ({len(label_btn)/max(1,len(label_df))*100:.1f}%)")

samples = []
for _, row in button_clicks[button_clicks['label_set'].apply(lambda s: bool(s & set(WEAK_LABELS)))].head(5).iterrows():
    samples.append({'labels': row['label_set'], 'customer_text': row['customer_text']})
print("  Sample button-click conversations:")
print_samples(samples)

# ═════════════════════════════════════════════════════════════════════════
# SECTION B: ANNOTATION INCONSISTENCY
# ═════════════════════════════════════════════════════════════════════════
print_separator("B. ANNOTATION INCONSISTENCY (deep check)")

# ── B6: L1 without L2 but customer asks about THEIR subscription ────────
print_subsection("B6: L1 without L2 but customer asks about THEIR subscription")
personal_kw = ["của tôi", "số tôi", "thuê bao tôi", "sim tôi", "tài khoản tôi",
               "gói tôi đang", "đang dùng gói", "gói mình đang", "số mình",
               "thuê bao mình", "sim mình", "tài khoản mình", "gói cước hiện tại",
               "gói đang sử dụng", "gói đang dùng", "thuê bao của"]
l1_no_l2 = df[(df['has_L1']) & (~df['has_L2'])]
mislabel_b6 = []
for _, row in l1_no_l2.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in personal_kw if kw in ct]
    if found:
        mislabel_b6.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Personal keywords: {found}"})
print(f"  L1-only (no L2) with personal subscription keywords: {len(mislabel_b6)}/{len(l1_no_l2)} ({len(mislabel_b6)/max(1,len(l1_no_l2))*100:.1f}%)")
print_samples(mislabel_b6)

# ── B7: L2 without L1 but customer asks GENERAL questions ───────────────
print_subsection("B7: L2 without L1 but customer asks GENERAL questions")
general_kw = ["có gói nào", "giá bao nhiêu", "gói nào rẻ", "danh sách gói",
              "tư vấn gói", "có những gói", "gói nào tốt", "gói nào phù hợp",
              "cho mình hỏi gói", "muốn biết gói", "giới thiệu gói",
              "thông tin về gói", "các gói", "bảng giá"]
l2_no_l1 = df[(df['has_L2']) & (~df['has_L1'])]
mislabel_b7 = []
for _, row in l2_no_l1.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in general_kw if kw in ct]
    if found:
        mislabel_b7.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"General keywords: {found}"})
print(f"  L2-only (no L1) with general inquiry keywords: {len(mislabel_b7)}/{len(l2_no_l1)} ({len(mislabel_b7)/max(1,len(l2_no_l1))*100:.1f}%)")
print_samples(mislabel_b7)

# ── B8: L3 without L5 but customer mentions renewal ─────────────────────
print_subsection("B8: L3 without L5 but customer mentions renewal")
renewal_kw = ["gia hạn", "hết hạn", "hết gói", "duy trì", "renew",
              "đã hết", "sắp hết", "gói hết"]
l3_no_l5 = df[(df['has_L3']) & (~df['has_L5'])]
mislabel_b8 = []
for _, row in l3_no_l5.iterrows():
    ct = row['customer_text'].lower()
    # Exclude button text
    ct_cleaned = ct.replace("đăng ký và gia hạn gói di động", "")
    found = [kw for kw in renewal_kw if kw in ct_cleaned]
    if found:
        mislabel_b8.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Renewal keywords: {found}"})
print(f"  L3-only (no L5) with renewal keywords: {len(mislabel_b8)}/{len(l3_no_l5)} ({len(mislabel_b8)/max(1,len(l3_no_l5))*100:.1f}%)")
print_samples(mislabel_b8)

# ── B9: L3 alone but customer asks product info ─────────────────────────
print_subsection("B9: L3 alone but customer asks product info (should co-label L1/L2)")
info_kw = ["giá bao nhiêu", "bao nhiêu tiền", "gói gì", "có gói nào", "thông tin gói",
           "tư vấn", "cho hỏi", "hỏi về", "muốn biết", "gói nào"]
l3_alone = df[(df['has_L3']) & (df['n_labels'] == 1)]
mislabel_b9 = []
for _, row in l3_alone.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in info_kw if kw in ct]
    if found:
        mislabel_b9.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Info keywords: {found}"})
print(f"  L3-alone with info-seeking keywords: {len(mislabel_b9)}/{len(l3_alone)} ({len(mislabel_b9)/max(1,len(l3_alone))*100:.1f}%)")
print_samples(mislabel_b9)

# ── B10: L9 without L10 but network keywords ────────────────────────────
print_subsection("B10: L9 without L10 but mobile/network keywords")
network_kw = ["sóng", "4g", "3g", "5g", "di động", "mất sóng", "tín hiệu",
              "wifi", "mạng yếu", "mạng chập chờn", "kết nối mạng", "tốc độ mạng",
              "lag", "chậm mạng", "đứt mạng", "mất mạng"]
l9_no_l10 = df[(df['has_L9']) & (~df['has_L10'])]
mislabel_b10 = []
for _, row in l9_no_l10.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in network_kw if kw in ct]
    if found:
        mislabel_b10.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Network keywords: {found}"})
print(f"  L9-only (no L10) with network keywords: {len(mislabel_b10)}/{len(l9_no_l10)} ({len(mislabel_b10)/max(1,len(l9_no_l10))*100:.1f}%)")
print_samples(mislabel_b10)

# ── B11: L9 without L13 but outage keywords ─────────────────────────────
print_subsection("B11: L9 without L13 but outage/failure keywords")
outage_kw = ["mất kết nối", "không hoạt động", "modem hỏng", "đèn đỏ", "hỏng",
             "không dùng được", "không sử dụng được", "không truy cập",
             "mất internet", "mất wifi", "không vào mạng", "không có mạng",
             "mất tín hiệu", "đứt cáp", "không lên mạng"]
l9_no_l13 = df[(df['has_L9']) & (~df['has_L13'])]
mislabel_b11 = []
for _, row in l9_no_l13.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in outage_kw if kw in ct]
    if found:
        mislabel_b11.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Outage keywords: {found}"})
print(f"  L9-only (no L13) with outage keywords: {len(mislabel_b11)}/{len(l9_no_l13)} ({len(mislabel_b11)/max(1,len(l9_no_l13))*100:.1f}%)")
print_samples(mislabel_b11)

# ── B12: L8 without L9 but service quality complaint ────────────────────
print_subsection("B12: L8 without L9 but also mentions service quality problems")
service_quality_kw = ["chất lượng dịch vụ", "dịch vụ kém", "dịch vụ tệ",
                      "không hài lòng", "chậm", "lâu", "mất nhiều thời gian",
                      "không giải quyết", "chờ lâu", "phiền phức", "bất tiện"]
l8_no_l9 = df[(df['has_L8']) & (~df['has_L9'])]
mislabel_b12 = []
for _, row in l8_no_l9.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in service_quality_kw if kw in ct]
    if found:
        mislabel_b12.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': f"Service quality keywords: {found}"})
print(f"  L8-only (no L9) with service quality keywords: {len(mislabel_b12)}/{len(l8_no_l9)} ({len(mislabel_b12)/max(1,len(l8_no_l9))*100:.1f}%)")
print_samples(mislabel_b12)

# ── B13: L8 labeled but NO staff/service keywords at all ────────────────
print_subsection("B13: L8 labeled but NO staff/serving complaint keywords at all")
staff_kw = ["nhân viên", "tổng đài", "tư vấn viên", "hỗ trợ", "phục vụ",
            "thái độ", "trả lời", "gọi lại", "liên hệ", "gọi điện",
            "phản ánh", "khiếu nại", "đề nghị", "yêu cầu", "than phiền",
            "không hài lòng", "bực mình", "tức giận", "chửi", "mắng",
            "lừa đảo", "không uy tín", "dở", "kém", "tệ",
            "chờ lâu", "không nghe máy", "không giải quyết",
            "đăng ký không đồng ý", "trừ tiền", "thu sai"]
l8_all = df[df['has_L8']]
no_staff_kw = []
for _, row in l8_all.iterrows():
    ct = row['customer_text'].lower()
    found = [kw for kw in staff_kw if kw in ct]
    if not found:
        no_staff_kw.append({'labels': row['label_set'], 'customer_text': row['customer_text'],
                           'note': "NO complaint keywords found in customer text"})
print(f"  L8 with NO complaint keywords in customer text: {len(no_staff_kw)}/{len(l8_all)} ({len(no_staff_kw)/max(1,len(l8_all))*100:.1f}%)")
print_samples(no_staff_kw)

# ═════════════════════════════════════════════════════════════════════════
# SECTION C: LABEL DEFINITION PROBLEMS
# ═════════════════════════════════════════════════════════════════════════
print_separator("C. LABEL DEFINITION PROBLEMS")

# ── C14-C16: Vocabulary overlap (bigrams) ────────────────────────────────
def compute_top_bigrams(label_id, n=50):
    label_df = df[df[f'has_L{label_id}']]
    all_bigrams = []
    for ct in label_df['customer_text']:
        all_bigrams.extend(get_bigrams(ct.lower()))
    counter = Counter(all_bigrams)
    return set(b for b, _ in counter.most_common(n))

print_subsection("C14: L1/L2 vocabulary overlap (top 50 bigrams)")
bg1 = compute_top_bigrams(1, 50)
bg2 = compute_top_bigrams(2, 50)
j12 = jaccard(bg1, bg2)
overlap_12 = bg1 & bg2
print(f"  L1 top-50 bigrams: {len(bg1)}")
print(f"  L2 top-50 bigrams: {len(bg2)}")
print(f"  Jaccard similarity: {j12:.3f}")
print(f"  Overlapping bigrams ({len(overlap_12)}): {sorted(overlap_12)[:15]}")

print_subsection("C15: L8/L9 vocabulary overlap (top 50 bigrams)")
bg8 = compute_top_bigrams(8, 50)
bg9 = compute_top_bigrams(9, 50)
j89 = jaccard(bg8, bg9)
overlap_89 = bg8 & bg9
print(f"  L8 top-50 bigrams: {len(bg8)}")
print(f"  L9 top-50 bigrams: {len(bg9)}")
print(f"  Jaccard similarity: {j89:.3f}")
print(f"  Overlapping bigrams ({len(overlap_89)}): {sorted(overlap_89)[:15]}")

print_subsection("C16: L3/L5 vocabulary overlap (top 50 bigrams)")
bg3 = compute_top_bigrams(3, 50)
bg5 = compute_top_bigrams(5, 50)
j35 = jaccard(bg3, bg5)
overlap_35 = bg3 & bg5
print(f"  L3 top-50 bigrams: {len(bg3)}")
print(f"  L5 top-50 bigrams: {len(bg5)}")
print(f"  Jaccard similarity: {j35:.3f}")
print(f"  Overlapping bigrams ({len(overlap_35)}): {sorted(overlap_35)[:15]}")

# Also check L9/L10, L9/L13, L12/L13
for pair_name, la, lb in [("L9/L10", 9, 10), ("L9/L13", 9, 13), ("L12/L13", 12, 13)]:
    bga = compute_top_bigrams(la, 50)
    bgb = compute_top_bigrams(lb, 50)
    jab = jaccard(bga, bgb)
    print(f"  {pair_name} Jaccard: {jab:.3f} (overlap: {len(bga & bgb)})")

# ── C17: Labels that NEVER co-occur but semantically should ──────────────
print_subsection("C17: Labels that NEVER/RARELY co-occur but semantically should")
cooccur = np.zeros((14, 14), dtype=int)
for _, row in df.iterrows():
    labels = sorted(row['label_set'])
    for i, j in combinations(labels, 2):
        cooccur[i][j] += 1
        cooccur[j][i] += 1

semantic_pairs = [(1, 2), (1, 3), (2, 3), (2, 5), (3, 5), (8, 9), (9, 10), (9, 13), (12, 13)]
for la, lb in semantic_pairs:
    count_a = df[f'has_L{la}'].sum()
    count_b = df[f'has_L{lb}'].sum()
    co = cooccur[la][lb]
    min_count = min(count_a, count_b)
    co_rate = co / max(1, min_count) * 100
    print(f"  {SHORT_NAMES[la]:20s} + {SHORT_NAMES[lb]:20s}: co-occur {co:4d} times "
          f"(of min({count_a},{count_b})={min_count} → {co_rate:.1f}%)")

# ── C18: Labels that ALWAYS co-occur ─────────────────────────────────────
print_subsection("C18: Labels that ALWAYS co-occur (redundant?)")
for la in range(14):
    count_a = df[f'has_L{la}'].sum()
    if count_a < 10:
        continue
    for lb in range(la + 1, 14):
        count_b = df[f'has_L{lb}'].sum()
        co = cooccur[la][lb]
        if co > 0.5 * min(count_a, count_b) and min(count_a, count_b) > 10:
            print(f"  {SHORT_NAMES[la]} + {SHORT_NAMES[lb]}: "
                  f"co-occur {co} / min({count_a},{count_b}) = {co/max(1,min(count_a,count_b))*100:.1f}%")

# ═════════════════════════════════════════════════════════════════════════
# SECTION D: TEXT LENGTH AND CONTENT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════
print_separator("D. TEXT LENGTH AND CONTENT ANALYSIS")

# ── D19: Average customer text length per label ─────────────────────────
print_subsection("D19: Average customer text length per label (words)")
for lid in range(14):
    label_df = df[df[f'has_L{lid}']]
    avg_words = label_df['cust_words'].mean()
    median_words = label_df['cust_words'].median()
    weak = " *** WEAK" if lid in WEAK_LABELS else ""
    print(f"  {SHORT_NAMES[lid]:20s}: mean={avg_words:6.1f}, median={median_words:5.0f}{weak}")

# ── D20: All customer text < 5 words ────────────────────────────────────
print_subsection("D20: Conversations with ALL customer text < 5 words")
ultra_short = df[df['cust_words'] < 5]
print(f"  Total: {len(ultra_short)} / {len(df)} ({len(ultra_short)/len(df)*100:.1f}%)")
for lid in WEAK_LABELS:
    label_df = df[df[f'has_L{lid}']]
    label_us = label_df[label_df['cust_words'] < 5]
    print(f"  {SHORT_NAMES[lid]}: {len(label_us)}/{len(label_df)} ({len(label_us)/max(1,len(label_df))*100:.1f}%)")

# ── D21: Label distribution single vs multi-label ───────────────────────
print_subsection("D21: Label distribution in single-label vs multi-label conversations")
single = df[df['n_labels'] == 1]
multi = df[df['n_labels'] > 1]
print(f"  Single-label conversations: {len(single)} ({len(single)/len(df)*100:.1f}%)")
print(f"  Multi-label conversations: {len(multi)} ({len(multi)/len(df)*100:.1f}%)")
print(f"\n  {'Label':20s} | {'Single':>8s} | {'Multi':>8s} | {'% Single':>10s}")
print(f"  {'-'*20}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}")
for lid in range(14):
    s_count = single[single[f'has_L{lid}']].shape[0]
    m_count = multi[multi[f'has_L{lid}']].shape[0]
    total = s_count + m_count
    pct_single = s_count / max(1, total) * 100
    weak = " ***" if lid in WEAK_LABELS else ""
    print(f"  {SHORT_NAMES[lid]:20s} | {s_count:8d} | {m_count:8d} | {pct_single:9.1f}%{weak}")

# ── D22: Bot text ratio per label ────────────────────────────────────────
print_subsection("D22: Bot text ratio per label (bot_words / total_words)")
for lid in range(14):
    label_df = df[df[f'has_L{lid}']]
    # Avoid division by zero
    ratios = label_df['bot_words'] / label_df['total_words'].clip(lower=1)
    mean_ratio = ratios.mean()
    weak = " *** WEAK" if lid in WEAK_LABELS else ""
    print(f"  {SHORT_NAMES[lid]:20s}: bot_ratio={mean_ratio:.3f}{weak}")

# ═════════════════════════════════════════════════════════════════════════
# SECTION E: CROSS-LABEL CONFUSION PATTERNS
# ═════════════════════════════════════════════════════════════════════════
print_separator("E. CROSS-LABEL CONFUSION PATTERNS")

# ── E23: Similar conversations with different labels ─────────────────────
print_subsection("E23: Similar conversations with DIFFERENT labels (Jaccard > 0.5)")
# Only check weak-label conversations to keep it manageable
weak_df = df[df['label_set'].apply(lambda s: bool(s & set(WEAK_LABELS)))].copy()
# Sample if too many
if len(weak_df) > 2000:
    weak_sample = weak_df.sample(2000, random_state=42)
else:
    weak_sample = weak_df

# Precompute word sets
weak_sample = weak_sample.copy()
weak_sample['word_set'] = weak_sample['customer_text'].apply(
    lambda t: set(t.lower().split()) if t.strip() else set()
)

# Find similar pairs with different labels
confusion_pairs = []
indices = weak_sample.index.tolist()
for i_idx in range(len(indices)):
    if i_idx % 500 == 0 and i_idx > 0:
        print(f"  ... checking pair {i_idx}/{len(indices)}...")
    for j_idx in range(i_idx + 1, min(i_idx + 200, len(indices))):  # limit neighbors
        row_i = weak_sample.loc[indices[i_idx]]
        row_j = weak_sample.loc[indices[j_idx]]
        ws_i = row_i['word_set']
        ws_j = row_j['word_set']
        if len(ws_i) < 3 or len(ws_j) < 3:
            continue
        j_sim = jaccard(ws_i, ws_j)
        if j_sim > 0.5 and row_i['label_set'] != row_j['label_set']:
            confusion_pairs.append({
                'sim': j_sim,
                'text_i': row_i['customer_text'],
                'text_j': row_j['customer_text'],
                'labels_i': row_i['label_set'],
                'labels_j': row_j['label_set'],
            })

print(f"  Found {len(confusion_pairs)} pairs with Jaccard > 0.5 but different labels")

# Analyze which label pairs are most confused
confusion_counter = Counter()
for p in confusion_pairs:
    diff = p['labels_i'].symmetric_difference(p['labels_j'])
    for l in diff:
        if l in WEAK_LABELS:
            confusion_counter[l] += 1
print(f"  Confusion involvement by weak label:")
for lid, cnt in confusion_counter.most_common():
    print(f"    {SHORT_NAMES.get(lid, lid)}: {cnt} confusion pairs")

# Show top examples
confusion_pairs.sort(key=lambda x: -x['sim'])
for i, p in enumerate(confusion_pairs[:5]):
    print(f"\n  Confusion pair {i+1} (Jaccard={p['sim']:.3f}):")
    print(f"    Conv A labels: {labels_str(p['labels_i'])}")
    print(f"    Conv A text: {trunc(p['text_i'])}")
    print(f"    Conv B labels: {labels_str(p['labels_j'])}")
    print(f"    Conv B text: {trunc(p['text_j'])}")

# ── E24: L1/L2 distinction based on customer vs bot/advisor ─────────────
print_subsection("E24: L1 vs L2 - is distinction based on customer text or bot/advisor response?")

# Compare customer text similarity between L1-only and L2-only
l1_only = df[(df['has_L1']) & (~df['has_L2'])]
l2_only = df[(df['has_L2']) & (~df['has_L1'])]
l1_both = df[(df['has_L1']) & (df['has_L2'])]

print(f"  L1 only (no L2): {len(l1_only)}")
print(f"  L2 only (no L1): {len(l2_only)}")
print(f"  L1 + L2 together: {len(l1_both)}")

# Top unigrams for L1-only vs L2-only customer text
def top_words(subset, n=30):
    all_words = []
    for ct in subset['customer_text']:
        all_words.extend(ct.lower().split())
    return Counter(all_words).most_common(n)

l1_words = set(w for w, _ in top_words(l1_only, 40))
l2_words = set(w for w, _ in top_words(l2_only, 40))
only_l1 = l1_words - l2_words
only_l2 = l2_words - l1_words
shared = l1_words & l2_words

print(f"\n  Top-40 unigrams comparison:")
print(f"  Only in L1 customer text: {sorted(only_l1)[:15]}")
print(f"  Only in L2 customer text: {sorted(only_l2)[:15]}")
print(f"  Shared: {len(shared)} / {len(l1_words | l2_words)} ({len(shared)/max(1,len(l1_words|l2_words))*100:.1f}%)")

# Check if bot/advisor mentions different things
print(f"\n  Bot text analysis:")
l1_bot_words = set(w for w, _ in top_words(l1_only.rename(columns={'bot_text': 'customer_text_orig'}).assign(customer_text=l1_only['bot_text']), 30))
l2_bot_words = set(w for w, _ in top_words(l2_only.rename(columns={'bot_text': 'customer_text_orig'}).assign(customer_text=l2_only['bot_text']), 30))

# Actually let me redo this properly
def top_words_from_col(subset, col, n=30):
    all_words = []
    for ct in subset[col]:
        if isinstance(ct, str):
            all_words.extend(ct.lower().split())
    return Counter(all_words).most_common(n)

l1_bot_top = set(w for w, _ in top_words_from_col(l1_only, 'bot_text', 40))
l2_bot_top = set(w for w, _ in top_words_from_col(l2_only, 'bot_text', 40))
bot_only_l1 = l1_bot_top - l2_bot_top
bot_only_l2 = l2_bot_top - l1_bot_top
print(f"  Bot words only in L1: {sorted(bot_only_l1)[:10]}")
print(f"  Bot words only in L2: {sorted(bot_only_l2)[:10]}")

# Check: how many L1-only have same customer text as some L2-only?
print(f"\n  Cross-check: L1-only conversations whose customer text also appears in L2-only:")
l1_cust_texts = set(l1_only['customer_text'].str.lower().str.strip())
l2_cust_texts = set(l2_only['customer_text'].str.lower().str.strip())
identical = l1_cust_texts & l2_cust_texts
# Remove empty
identical = {t for t in identical if len(t) > 10}
print(f"  Identical customer texts appearing in both L1-only and L2-only: {len(identical)}")
for t in list(identical)[:5]:
    print(f"    \"{trunc(t)}\"")

# ═════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═════════════════════════════════════════════════════════════════════════
print_separator("SUMMARY OF ALL FINDINGS")

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ROOT CAUSES FOR LOW F1 IN WEAK LABELS - COMPREHENSIVE SUMMARY            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║  The quantitative findings above reveal these systematic issues:            ║
║                                                                            ║
║  1. DATA NOISE: Short/empty customer text, bot-only conversations,         ║
║     button-click-only interactions provide insufficient signal               ║
║                                                                            ║
║  2. ANNOTATION INCONSISTENCY: Same customer intent labeled differently     ║
║     across conversations (esp. L1/L2 and L8/L9)                            ║
║                                                                            ║
║  3. LABEL BOUNDARY AMBIGUITY: High vocabulary overlap between              ║
║     confusable pairs means the model can't learn clear boundaries          ║
║                                                                            ║
║  4. MISSING CO-LABELS: Labels that should co-occur often don't,            ║
║     creating artificial mutual exclusivity                                  ║
║                                                                            ║
║  5. LABEL LEAKAGE FROM BOT/ADVISOR: L1 vs L2 distinction sometimes        ║
║     depends on bot response, not customer intent                            ║
║                                                                            ║
║  See detailed counts and samples above for each specific issue.             ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

print("Analysis complete.")
