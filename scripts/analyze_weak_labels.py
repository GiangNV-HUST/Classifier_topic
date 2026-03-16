"""
Analyze weak labels (L1, L2, L3, L8, L9) to understand low F1 scores.
Investigates co-occurrence, annotation consistency, keyword distribution,
and provides sample inspection for suspicious patterns.

Target: data/DataClean_Combined_FINAL_relabeled.xlsx
"""

import sys
import io
import os
import warnings

# Handle Vietnamese encoding on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings("ignore")

import pandas as pd
import re
from collections import Counter, defaultdict
from itertools import combinations

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TOPICS = [
    "Khách hàng tra cứu thông tin thẻ cào",
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",
    "Khách hàng có nhu cầu gia hạn",
    "Khách hàng có nhu cầu khôi phục dịch vụ",
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",
    "Khách hàng phản ánh về chất lượng phục vụ",
    "Khách hàng phản ánh về chất lượng dịch vụ",
    "Khách hàng phản ánh về chất lượng mạng",
    "Khách hàng phản ánh về cước",
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",
    "Khách hàng báo hỏng dịch vụ",
]

TOPIC_SHORT = [
    "The cao", "SPDV chung", "SPDV thue bao", "Dang ky moi",
    "Thay doi TT", "Gia han", "Khoi phuc", "Cat huy",
    "CL phuc vu", "CL dich vu", "CL mang", "Cuoc",
    "Ho tro KT", "Bao hong",
]

TOPIC_TO_IDX = {t: i for i, t in enumerate(TOPICS)}
WEAK_LABELS = [1, 2, 3, 8, 9]

# Strict keywords: only checked in customer text [Khach]:
STRICT_KEYWORDS = {
    1: ["gói cước", "dịch vụ", "sản phẩm", "khuyến mãi", "ưu đãi", "data", "tốc độ",
        "giá", "phí", "tra cứu", "thông tin", "gói nào", "gói gì", "có gói"],
    2: ["thuê bao", "số điện thoại", "sim", "tài khoản", "số dư", "hạn sử dụng",
        "gói cước đang dùng", "gói đang sử dụng", "gói hiện tại", "data còn",
        "dung lượng còn", "ngày hết hạn", "tra cứu"],
    3: ["đăng ký", "lắp đặt", "lắp mới", "mua", "hòa mạng", "mở mới",
        "đăng kí", "dk", "muốn dùng", "muốn sử dụng", "cài đặt"],
    8: ["thái độ", "phục vụ", "nhân viên", "tư vấn viên", "tổng đài", "chờ lâu",
        "không nghe máy", "không liên lạc", "chăm sóc", "hỗ trợ kém",
        "phản ánh nhân viên", "tư vấn sai"],
    9: ["chất lượng", "dịch vụ kém", "không hài lòng", "dịch vụ tệ",
        "không ổn định", "hay lỗi", "trục trặc", "không tốt", "chập chờn",
        "phản ánh dịch vụ", "dịch vụ chán"],
}

# Confusable pairs to analyze
CONFUSABLE_PAIRS = [(1, 2), (3, 5), (8, 9), (9, 13), (8, 12)]

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "DataClean_Combined_FINAL_relabeled.xlsx"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_labels(label_str):
    """Parse pipe-separated full label names into list of label indices."""
    if pd.isna(label_str):
        return []
    indices = []
    for part in str(label_str).split('|'):
        part = part.strip()
        if part in TOPIC_TO_IDX:
            indices.append(TOPIC_TO_IDX[part])
    return sorted(set(indices))


def extract_customer_text(chat_history):
    """Extract only customer lines from chat history."""
    if pd.isna(chat_history):
        return ""
    lines = str(chat_history).split("\n")
    customer_lines = []
    for line in lines:
        s = line.strip()
        if s.startswith("[Khách]") or s.startswith("[KH]"):
            text = re.sub(r'^\[(Khách|KH)\]\s*:?\s*', '', s)
            customer_lines.append(text.lower())
    return " ".join(customer_lines)


def get_bigrams(text):
    """Extract word bigrams from Vietnamese text."""
    words = re.findall(
        r'[a-záàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]+',
        text.lower()
    )
    return [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]


def trunc(text, n=300):
    if pd.isna(text):
        return "<empty>"
    s = str(text)
    return s[:n] + "..." if len(s) > n else s


def separator(title):
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Loading data from: {DATA_PATH}")
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # Parse labels
    df['label_list'] = df['Labels'].apply(parse_labels)
    df['num_labels'] = df['label_list'].apply(len)

    # Filter valid
    df_valid = df[df['num_labels'] > 0].copy()
    print(f"Rows with valid labels: {len(df_valid)}")

    # Extract customer text
    df_valid['customer_text'] = df_valid['Chat History'].apply(extract_customer_text)

    # Create binary columns
    for i in range(14):
        df_valid[f'L{i}'] = df_valid['label_list'].apply(lambda x, idx=i: 1 if idx in x else 0)

    # ===================================================================
    # 0. LABEL DISTRIBUTION
    # ===================================================================
    separator("0. LABEL DISTRIBUTION")
    label_counts = {}
    for i in range(14):
        label_counts[i] = df_valid[f'L{i}'].sum()

    sorted_labels = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)
    mx = max(label_counts.values())
    print(f"\n{'Label':>5} | {'Name':>15} | {'Count':>6} | {'%':>6} | Bar")
    print("-" * 75)
    for idx, count in sorted_labels:
        pct = count / len(df_valid) * 100
        bar = '#' * int(count / mx * 30)
        w = " *** WEAK" if idx in WEAK_LABELS else ""
        print(f"  L{idx:<2} | {TOPIC_SHORT[idx]:>15} | {count:>6} | {pct:>5.1f}% | {bar}{w}")

    print(f"\nTotal valid conversations: {len(df_valid)}")
    print(f"Mean labels/conv: {df_valid['num_labels'].mean():.2f}")
    print(f"Label count distribution:")
    for n, cnt in sorted(Counter(df_valid['num_labels'].values).items()):
        print(f"  {n} labels: {cnt} ({cnt / len(df_valid) * 100:.1f}%)")

    arr = list(label_counts.values())
    print(f"\nImbalance ratio (max/min): {max(arr)}/{min(arr)} = {max(arr) / min(arr):.1f}x")

    # ===================================================================
    # 1. CO-OCCURRENCE ANALYSIS
    # ===================================================================
    separator("1. CO-OCCURRENCE ANALYSIS FOR WEAK LABELS")

    for wl in WEAK_LABELS:
        print(f"\n--- L{wl} ({TOPIC_SHORT[wl]}) ---")
        mask = df_valid[f'L{wl}'] == 1
        sub = df_valid[mask]
        total = len(sub)
        alone = (sub['num_labels'] == 1).sum()
        multi = total - alone
        print(f"  Total: {total}, Alone: {alone} ({alone / total * 100:.1f}%), Multi-label: {multi} ({multi / total * 100:.1f}%)")

        cooccur = {}
        for o in range(14):
            if o == wl:
                continue
            c = sub[f'L{o}'].sum()
            if c > 0:
                cooccur[o] = c

        print(f"  Top co-occurring labels:")
        for oi, cnt in sorted(cooccur.items(), key=lambda x: x[1], reverse=True)[:7]:
            pct = cnt / total * 100
            print(f"    + L{oi:>2} ({TOPIC_SHORT[oi]:>15}): {cnt:>4} ({pct:>5.1f}%)")

    # ===================================================================
    # 1b. CO-OCCURRENCE MATRIX (WEAK x WEAK)
    # ===================================================================
    separator("1b. CO-OCCURRENCE MATRIX (WEAK LABELS)")
    header = f"{'':>15}"
    for j in WEAK_LABELS:
        header += f" | L{j:>2}"
    print(f"\n{header}")
    print("-" * 55)
    for i in WEAK_LABELS:
        row_str = f"L{i:>2} {TOPIC_SHORT[i]:>11}"
        for j in WEAK_LABELS:
            if i == j:
                cnt = df_valid[f'L{i}'].sum()
            else:
                cnt = ((df_valid[f'L{i}'] == 1) & (df_valid[f'L{j}'] == 1)).sum()
            row_str += f" | {cnt:>3}"
        print(row_str)

    # ===================================================================
    # 2. ANNOTATION CONSISTENCY (keyword in customer text)
    # ===================================================================
    separator("2. ANNOTATION CONSISTENCY CHECK (keywords in customer text)")

    for wl in WEAK_LABELS:
        print(f"\n--- L{wl} ({TOPIC_SHORT[wl]}) ---")
        keywords = STRICT_KEYWORDS[wl]
        mask_pos = df_valid[f'L{wl}'] == 1
        mask_neg = df_valid[f'L{wl}'] == 0

        pos_samples = df_valid[mask_pos]
        neg_samples = df_valid[mask_neg]

        # Positive: how many have at least one keyword?
        pos_has_kw = 0
        kw_counts_pos = Counter()
        for _, row in pos_samples.iterrows():
            ctext = row['customer_text']
            found = False
            for kw in keywords:
                if kw in ctext:
                    kw_counts_pos[kw] += 1
                    found = True
            if found:
                pos_has_kw += 1

        # Negative: how many have keywords (potential FN or shared vocab)?
        neg_has_kw = 0
        kw_counts_neg = Counter()
        for _, row in neg_samples.iterrows():
            ctext = row['customer_text']
            found = False
            for kw in keywords:
                if kw in ctext:
                    kw_counts_neg[kw] += 1
                    found = True
            if found:
                neg_has_kw += 1

        total_pos = len(pos_samples)
        total_neg = len(neg_samples)
        print(f"  Positive samples with keywords: {pos_has_kw}/{total_pos} ({pos_has_kw / total_pos * 100:.1f}%)")
        print(f"  Negative samples with keywords: {neg_has_kw}/{total_neg} ({neg_has_kw / total_neg * 100:.1f}%) [shared vocab / potential FN]")

        no_kw = total_pos - pos_has_kw
        if no_kw > 0:
            print(f"  ** {no_kw} positive samples have NONE of the strict keywords!")

        print(f"  Per-keyword hit rates:")
        for kw, cnt in kw_counts_pos.most_common(8):
            neg_cnt = kw_counts_neg.get(kw, 0)
            specificity = cnt / (cnt + neg_cnt) * 100 if (cnt + neg_cnt) > 0 else 0
            print(f"    '{kw}': pos={cnt}/{total_pos}, neg={neg_cnt}/{total_neg}, specificity={specificity:.0f}%")

    # ===================================================================
    # 3. KEYWORD / BIGRAM DISTRIBUTION
    # ===================================================================
    separator("3. TOP BIGRAMS PER WEAK LABEL (customer text)")

    bigram_by_label = {}
    for wl in WEAK_LABELS:
        mask = df_valid[f'L{wl}'] == 1
        all_bigrams = Counter()
        for _, row in df_valid[mask].iterrows():
            bgs = get_bigrams(row['customer_text'])
            all_bigrams.update(bgs)
        bigram_by_label[wl] = all_bigrams

        print(f"\n--- L{wl} ({TOPIC_SHORT[wl]}) - Top 15 bigrams ---")
        for bg, cnt in all_bigrams.most_common(15):
            print(f"    '{bg}': {cnt}")

    separator("3b. BIGRAM OVERLAP BETWEEN CONFUSABLE PAIRS")
    for la, lb in CONFUSABLE_PAIRS:
        if la not in bigram_by_label or lb not in bigram_by_label:
            continue
        bg_a = set(k for k, _ in bigram_by_label.get(la, Counter()).most_common(30))
        bg_b = set(k for k, _ in bigram_by_label.get(lb, Counter()).most_common(30))
        overlap = bg_a & bg_b
        print(f"\n  L{la} ({TOPIC_SHORT[la]}) vs L{lb} ({TOPIC_SHORT[lb]}): {len(overlap)} shared bigrams in top-30")
        if overlap:
            for bg in sorted(overlap):
                cnt_a = bigram_by_label[la][bg]
                cnt_b = bigram_by_label[lb][bg]
                print(f"    '{bg}': L{la}={cnt_a}, L{lb}={cnt_b}")

    # ===================================================================
    # 4. CONFUSABLE PAIR DETAILED ANALYSIS
    # ===================================================================
    separator("4. CONFUSABLE PAIR STATISTICS")

    for la, lb in CONFUSABLE_PAIRS:
        both = df_valid[(df_valid[f'L{la}'] == 1) & (df_valid[f'L{lb}'] == 1)]
        only_a = df_valid[(df_valid[f'L{la}'] == 1) & (df_valid[f'L{lb}'] == 0)]
        only_b = df_valid[(df_valid[f'L{la}'] == 0) & (df_valid[f'L{lb}'] == 1)]
        total_a = len(both) + len(only_a)
        total_b = len(both) + len(only_b)
        print(f"\n  L{la} ({TOPIC_SHORT[la]}) vs L{lb} ({TOPIC_SHORT[lb]}):")
        print(f"    Both: {len(both)}, Only L{la}: {len(only_a)}, Only L{lb}: {len(only_b)}")
        if total_a > 0:
            print(f"    Both as % of all L{la}: {len(both) / total_a * 100:.1f}%")
        if total_b > 0:
            print(f"    Both as % of all L{lb}: {len(both) / total_b * 100:.1f}%")
        union = len(both) + len(only_a) + len(only_b)
        if union > 0:
            jaccard = len(both) / union
            print(f"    Jaccard similarity: {jaccard:.3f}")

    # ===================================================================
    # 5. SAMPLE INSPECTION
    # ===================================================================
    separator("5. SAMPLE INSPECTION - SUSPICIOUS PATTERNS")

    # 5a. Samples with BOTH labels from confusable pairs
    for la, lb in CONFUSABLE_PAIRS:
        both = df_valid[(df_valid[f'L{la}'] == 1) & (df_valid[f'L{lb}'] == 1)]
        if len(both) > 0:
            print(f"\n--- Samples with BOTH L{la} ({TOPIC_SHORT[la]}) and L{lb} ({TOPIC_SHORT[lb]}) [showing up to 5] ---")
            sample = both.head(5)
            for i, (_, row) in enumerate(sample.iterrows()):
                labels_str = ", ".join([f"L{x}" for x in row['label_list']])
                ctext = row['customer_text'][:300]
                print(f"  [{i + 1}] Labels: [{labels_str}]")
                print(f"      Customer text: {ctext}")
                print()

    # 5b. Positive samples WITHOUT any strict keyword
    for wl in WEAK_LABELS:
        keywords = STRICT_KEYWORDS[wl]
        mask = df_valid[f'L{wl}'] == 1
        no_kw_samples = []
        for _, row in df_valid[mask].iterrows():
            ctext = row['customer_text']
            if not any(kw in ctext for kw in keywords):
                no_kw_samples.append(row)
            if len(no_kw_samples) >= 5:
                break

        if no_kw_samples:
            print(f"\n--- L{wl} ({TOPIC_SHORT[wl]}): Positive samples WITHOUT keywords [up to 5] ---")
            for i, row in enumerate(no_kw_samples):
                labels_str = ", ".join([f"L{x}" for x in row['label_list']])
                ctext = row['customer_text'][:300]
                print(f"  [{i + 1}] Labels: [{labels_str}]")
                print(f"      Customer text: {ctext}")
                print()

    # 5c. Negative samples WITH 3+ keywords (potential false negatives)
    for wl in WEAK_LABELS:
        keywords = STRICT_KEYWORDS[wl]
        mask = df_valid[f'L{wl}'] == 0
        fn_candidates = []
        for _, row in df_valid[mask].iterrows():
            ctext = row['customer_text']
            matched = [kw for kw in keywords if kw in ctext]
            if len(matched) >= 3:
                fn_candidates.append((row, matched))
            if len(fn_candidates) >= 5:
                break

        if fn_candidates:
            print(f"\n--- L{wl} ({TOPIC_SHORT[wl]}): Negative samples WITH 3+ keywords (potential FN) [up to 5] ---")
            for i, (row, kws) in enumerate(fn_candidates):
                labels_str = ", ".join([f"L{x}" for x in row['label_list']])
                ctext = row['customer_text'][:300]
                print(f"  [{i + 1}] Labels: [{labels_str}] | Matched keywords: {kws}")
                print(f"      Customer text: {ctext}")
                print()

    # ===================================================================
    # 6. TEXT LENGTH BY LABEL
    # ===================================================================
    separator("6. TEXT LENGTH BY WEAK LABEL")
    for wl in WEAK_LABELS:
        sub = df_valid[df_valid[f'L{wl}'] == 1]
        lens = sub['Chat History'].astype(str).str.len()
        print(f"  L{wl:>2} ({TOPIC_SHORT[wl]:>15}): mean={lens.mean():>7.0f}  med={lens.median():>7.0f}  min={lens.min():>5.0f}  max={lens.max():>7.0f}  n={len(sub)}")
    lens_all = df_valid['Chat History'].astype(str).str.len()
    print(f"  {'ALL':>22}: mean={lens_all.mean():>7.0f}  med={lens_all.median():>7.0f}  min={lens_all.min():>5.0f}  max={lens_all.max():>7.0f}  n={len(df_valid)}")

    # ===================================================================
    # 7. LABEL CONSISTENCY (duplicate texts)
    # ===================================================================
    separator("7. LABEL CONSISTENCY (duplicate texts with different labels)")
    df_valid['text_norm'] = df_valid['Chat History'].astype(str).str.strip().str[:500]
    dup_texts = df_valid.groupby('text_norm').filter(lambda x: len(x) > 1)
    if len(dup_texts) > 0:
        dup_groups = dup_texts.groupby('text_norm')
        incon = 0
        con = 0
        for text, group in dup_groups:
            labels_set = set(group['Labels'].astype(str).values)
            if len(labels_set) > 1:
                incon += 1
                if incon <= 5:
                    print(f"\n  Text: {trunc(text, 200)}")
                    for _, row in group.iterrows():
                        print(f"    -> Labels: {row['Labels']}")
            else:
                con += 1
        print(f"\n  Duplicate texts, DIFFERENT labels: {incon}")
        print(f"  Duplicate texts, SAME labels: {con}")
    else:
        print("  No duplicate texts found.")

    # ===================================================================
    # 8. SUMMARY
    # ===================================================================
    separator("8. SUMMARY OF FINDINGS")
    print("""
  This analysis investigates why L1, L2, L3, L8, L9 have low F1 scores.
  Key factors to check in the output above:

  1. HIGH CO-OCCURRENCE: If a weak label mostly appears with other labels,
     the model struggles to learn its unique signal.

  2. LOW KEYWORD COVERAGE: If many positive samples lack discriminative
     keywords in customer text, the label boundary is ambiguous.

  3. HIGH KEYWORD OVERLAP: If confusable pairs share many top bigrams,
     the model cannot distinguish them easily.

  4. SHARED VOCAB (low specificity): If negative samples frequently contain
     the same keywords as positive samples, keywords are not discriminative.

  5. BOTH-LABEL SAMPLES: High overlap in confusable pairs suggests
     annotation ambiguity or genuinely multi-topic conversations.

  6. ANNOTATION INCONSISTENCY: Same/similar texts with different labels
     introduce noise into training.
""")

    print("Analysis complete.")


if __name__ == "__main__":
    main()
