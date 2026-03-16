"""
Convert balanced_gemini_results.xlsx to JSON format for training

This script:
1. Reads the Excel file with columns: Session ID, Chat History, Label, Score, Reason
2. Groups by Session ID to handle multi-label cases
3. Creates multi-hot encoding for labels
4. Outputs JSON file compatible with the training pipeline
"""

import json
import sys
from pathlib import Path

# Handle Vietnamese encoding on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

# Import topics from config
from config import TOPICS

# Labels to exclude (noise/duplicate)
EXCLUDE_LABELS = [
    "Không phân loại được",
    "Khách hàng yêu cầu cắt hủy, thanh lý dịch vụ",  # duplicate of "Khách hàng có nhu cầu cắt hủy"
]

TOPIC_TO_IDX = {t: i for i, t in enumerate(TOPICS)}


def convert_excel_to_json(excel_path: str, output_path: str, min_score: float = 0.8):
    """
    Convert Excel data to JSON format

    Args:
        excel_path: Path to input Excel file
        output_path: Path to output JSON file
        min_score: Minimum score threshold for including a label (default 0.8)
    """
    print(f"Reading Excel file: {excel_path}")
    df = pd.read_excel(excel_path)

    print(f"Total rows: {len(df)}")
    print(f"Unique sessions: {df['Session ID'].nunique()}")

    # Filter by score threshold
    df_filtered = df[df['Score'] >= min_score].copy()
    print(f"Rows with score >= {min_score}: {len(df_filtered)}")

    # Filter out excluded labels
    df_filtered = df_filtered[~df_filtered['Label'].isin(EXCLUDE_LABELS)]
    print(f"Rows after excluding noise labels: {len(df_filtered)}")

    # Group by Session ID
    grouped = df_filtered.groupby('Session ID')

    data = []
    skipped_unknown_labels = set()

    for session_id, group in grouped:
        # Get chat history (same for all rows in group)
        chat_history = group['Chat History'].iloc[0]

        # Get all labels for this session
        labels = group['Label'].unique().tolist()

        # Create multi-hot encoding
        multi_hot = [0] * len(TOPICS)
        label_indices = []

        for label in labels:
            if label in TOPIC_TO_IDX:
                idx = TOPIC_TO_IDX[label]
                multi_hot[idx] = 1
                label_indices.append(idx)
            else:
                skipped_unknown_labels.add(label)

        # Skip if no valid labels
        if sum(multi_hot) == 0:
            continue

        sample = {
            "session_id": int(session_id),
            "conversation": chat_history,
            "multi_hot": multi_hot,
            "labels_1based": [i + 1 for i in label_indices],
            "label_names": [TOPICS[i] for i in label_indices],
        }
        data.append(sample)

    print(f"\nConverted {len(data)} sessions")

    if skipped_unknown_labels:
        print(f"\nSkipped unknown labels: {skipped_unknown_labels}")

    # Statistics
    num_labels_per_sample = [sum(d['multi_hot']) for d in data]
    print(f"\nLabel statistics:")
    print(f"  Min labels per sample: {min(num_labels_per_sample)}")
    print(f"  Max labels per sample: {max(num_labels_per_sample)}")
    print(f"  Avg labels per sample: {np.mean(num_labels_per_sample):.2f}")
    print(f"  Multi-label samples: {sum(1 for n in num_labels_per_sample if n > 1)}")

    # Label distribution
    label_counts = np.zeros(len(TOPICS))
    for d in data:
        label_counts += np.array(d['multi_hot'])

    print(f"\nLabel distribution:")
    for i, (topic, count) in enumerate(zip(TOPICS, label_counts)):
        short_name = topic[:50] + "..." if len(topic) > 50 else topic
        print(f"  {i:2d}: {short_name:<55} {int(count):>5}")

    # Save to JSON
    print(f"\nSaving to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Done!")
    return data


if __name__ == "__main__":
    # Paths
    data_dir = Path(__file__).parent.parent / "data"
    excel_path = data_dir / "balanced_gemini_results.xlsx"
    output_path = data_dir / "data_balanced.json"

    # Convert with default score threshold
    convert_excel_to_json(str(excel_path), str(output_path), min_score=0.8)
