"""
Merge relabeled results back into the original dataset.

Usage:
    python scripts/merge_labels.py

Input:
    data/DataClean_Combined_grouped.xlsx       -- original dataset (9,059 rows)
    data/ambiguous_samples_labeled.xlsx        -- labeled results (1,316 rows)

Output:
    data/DataClean_Combined_FINAL.xlsx         -- merged final dataset
    data/merge_report.txt                      -- merge summary report
"""

import sys
import io
from pathlib import Path

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd

# ============================================================================
# PATHS
# ============================================================================
script_dir = Path(__file__).parent
project_dir = script_dir.parent
ORIG_PATH   = project_dir / "data" / "DataClean_Combined_grouped.xlsx"
LABEL_PATH  = project_dir / "data" / "ambiguous_samples_labeled.xlsx"
OUT_PATH    = project_dir / "data" / "DataClean_Combined_FINAL.xlsx"
REPORT_PATH = project_dir / "data" / "merge_report.txt"

# ============================================================================
# LOAD
# ============================================================================
print(f"Loading original: {ORIG_PATH}")
df_orig = pd.read_excel(str(ORIG_PATH))
print(f"  {len(df_orig)} rows, columns: {list(df_orig.columns)}")

print(f"Loading labeled:  {LABEL_PATH}")
df_lab = pd.read_excel(str(LABEL_PATH))
print(f"  {len(df_lab)} rows")
print()

# ============================================================================
# MERGE LOGIC
#
# A row in the original dataset can appear in MULTIPLE pairs.
# For each appearance, Gemini independently decided labels.
# Strategy: union of all removed labels, union of all added labels.
# final = (current - all_removed) | all_added
# ============================================================================

def parse_labels(s):
    """Parse pipe-separated labels string into a list, preserving order."""
    if pd.isna(s):
        return []
    parts = [l.strip() for l in str(s).split('|') if l.strip()]
    return parts


# Group labeled rows by original_row
groups = df_lab.groupby('original_row')

# Track changes
changed_rows = 0
change_log = []

for orig_row_idx, group in groups:
    orig_row_idx = int(orig_row_idx)

    # Current labels from original dataset
    current_labels = parse_labels(df_orig.at[orig_row_idx, 'Labels'])
    current_set = set(current_labels)

    # Aggregate all decisions across pairs
    all_removed = set()
    all_added = set()

    for _, row in group.iterrows():
        if pd.isna(row['new_labels']) or str(row['decision']).startswith('ERROR'):
            continue
        new_labels = set(parse_labels(row['new_labels']))
        removed = current_set - new_labels
        added = new_labels - current_set
        all_removed |= removed
        all_added |= added

    # Compute final labels
    # Preserve original order for labels that are kept, append added ones
    final_kept = [l for l in current_labels if l not in all_removed]
    final_new = [l for l in sorted(all_added) if l not in set(final_kept)]
    final_labels = final_kept + final_new

    if not final_labels:
        # Fallback: keep current if somehow empty
        final_labels = current_labels

    # Write back if changed
    final_set = set(final_labels)
    if final_set != current_set:
        df_orig.at[orig_row_idx, 'Labels'] = ' | '.join(final_labels)
        df_orig.at[orig_row_idx, 'Label_Count'] = len(final_labels)
        changed_rows += 1
        change_log.append({
            'row': orig_row_idx,
            'old': ' | '.join(current_labels),
            'new': ' | '.join(final_labels),
            'removed': list(all_removed),
            'added': list(all_added),
            'n_pairs': len(group),
        })

print(f"Rows affected:    {len(groups)}")
print(f"Rows changed:     {changed_rows}")
print(f"Rows kept same:   {len(groups) - changed_rows}")
print()

# ============================================================================
# SAVE
# ============================================================================
df_orig.to_excel(str(OUT_PATH), index=False)
print(f"Saved: {OUT_PATH}")

# ============================================================================
# REPORT
# ============================================================================
report_lines = []
report_lines.append("=" * 70)
report_lines.append("MERGE REPORT")
report_lines.append("=" * 70)
report_lines.append(f"Original dataset:  {len(df_orig)} rows")
report_lines.append(f"Rows processed:    {len(groups)} unique conversations")
report_lines.append(f"Rows changed:      {changed_rows}")
report_lines.append(f"Rows unchanged:    {len(groups) - changed_rows}")
report_lines.append("")

# Label count distribution after merge
lc = df_orig['Label_Count']
report_lines.append("Label_Count distribution (FINAL):")
for n, cnt in lc.value_counts().sort_index().items():
    report_lines.append(f"  {n} labels: {cnt:5d} rows ({cnt/len(df_orig)*100:.1f}%)")
report_lines.append("")

# Most common labels removed
from collections import Counter
removed_counter = Counter()
added_counter = Counter()
for entry in change_log:
    for l in entry['removed']:
        removed_counter[l] += 1
    for l in entry['added']:
        added_counter[l] += 1

report_lines.append("Top labels REMOVED:")
for l, n in removed_counter.most_common(10):
    short = l.replace("Khách hàng ", "")
    report_lines.append(f"  {n:4d}x  {short}")
report_lines.append("")

if added_counter:
    report_lines.append("Top labels ADDED:")
    for l, n in added_counter.most_common(10):
        short = l.replace("Khách hàng ", "")
        report_lines.append(f"  {n:4d}x  {short}")
    report_lines.append("")

# Multi-pair rows
multi = [(e['row'], e['n_pairs'], e['old'], e['new']) for e in change_log if e['n_pairs'] > 1]
report_lines.append(f"Rows with multiple pair decisions: {len(multi)}")
if multi:
    report_lines.append("  (first 5 examples)")
    for row, n_pairs, old, new in multi[:5]:
        report_lines.append(f"  Row {row} ({n_pairs} pairs):")
        report_lines.append(f"    old: {old}")
        report_lines.append(f"    new: {new}")
report_lines.append("")
report_lines.append("=" * 70)

report_text = "\n".join(report_lines)
print()
print(report_text)

with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
    f.write(report_text)
print(f"\nReport saved: {REPORT_PATH}")
