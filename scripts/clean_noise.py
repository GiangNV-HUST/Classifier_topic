"""
Annotation Noise Detection & Cleaning

Phát hiện near-duplicate conversations với conflicting labels và xử lý:
1. TF-IDF vectorize toàn bộ dataset
2. Tìm cặp cosine similarity > threshold
3. So sánh labels: identical → OK, subset → keep superset, conflict → majority vote
4. Loại bỏ exact duplicates và unresolvable conflicts

Usage:
    python scripts/clean_noise.py
    python scripts/clean_noise.py --similarity_threshold 0.80
    python scripts/clean_noise.py --dry_run  # chỉ report, không save
"""

import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import preprocess_chat_history, filter_customer_only, load_data
from config import TOPICS


def parse_args():
    parser = argparse.ArgumentParser(description="Clean annotation noise")
    parser.add_argument("--data_path", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "DataClean_Combined_grouped.xlsx"))
    parser.add_argument("--output_path", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "data_cleaned.json"))
    parser.add_argument("--report_path", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "noise_report.json"))
    parser.add_argument("--similarity_threshold", type=float, default=0.85,
                        help="Cosine similarity threshold for near-duplicates")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only report, don't save cleaned data")
    return parser.parse_args()


def load_data_file(data_path: str):
    """Load data from JSON or Excel (reuse dataset.py load_data)"""
    data = load_data(data_path)
    print(f"Loaded {len(data)} samples from {data_path}")
    return data


def preprocess_texts(data):
    """Preprocess all conversations for comparison (customer-only for cleaner similarity)"""
    texts = []
    for item in data:
        text = preprocess_chat_history(item["conversation"])
        text = filter_customer_only(text)
        texts.append(text)
    return texts


def find_exact_duplicates(data, texts):
    """Find exact duplicate conversations"""
    text_to_indices = defaultdict(list)
    for i, text in enumerate(texts):
        text_to_indices[text].append(i)

    duplicate_groups = {text: indices for text, indices in text_to_indices.items() if len(indices) > 1}
    return duplicate_groups


def find_near_duplicates(texts, threshold=0.85):
    """Find near-duplicate pairs using TF-IDF + cosine similarity"""
    print("Computing TF-IDF vectors...")
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        max_features=50000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"TF-IDF matrix: {tfidf_matrix.shape}")

    print("Computing pairwise cosine similarity...")
    # Process in batches to avoid memory issues
    n = tfidf_matrix.shape[0]
    batch_size = 1000
    similar_pairs = []

    for i in range(0, n, batch_size):
        end_i = min(i + batch_size, n)
        sim_batch = cosine_similarity(tfidf_matrix[i:end_i], tfidf_matrix)

        for local_idx in range(end_i - i):
            global_idx = i + local_idx
            # Only look at upper triangle (j > global_idx)
            for j in range(global_idx + 1, n):
                if sim_batch[local_idx, j] >= threshold:
                    similar_pairs.append((global_idx, j, float(sim_batch[local_idx, j])))

        if i % 2000 == 0:
            print(f"  Processed {end_i}/{n} rows, found {len(similar_pairs)} pairs so far...")

    print(f"Found {len(similar_pairs)} pairs with similarity >= {threshold}")
    return similar_pairs


def classify_pair(labels_a, labels_b):
    """
    Classify relationship between two label vectors.
    Returns: 'identical', 'subset', 'conflict'
    """
    a = set(i for i, v in enumerate(labels_a) if v == 1)
    b = set(i for i, v in enumerate(labels_b) if v == 1)

    if a == b:
        return 'identical'
    elif a.issubset(b) or b.issubset(a):
        return 'subset'
    else:
        return 'conflict'


def build_conflict_clusters(data, similar_pairs):
    """Build clusters of conflicting near-duplicates using connected components"""
    n = len(data)

    # Filter pairs with conflicting labels
    conflict_pairs = []
    subset_pairs = []
    identical_pairs = []

    for i, j, sim in similar_pairs:
        rel = classify_pair(data[i]["multi_hot"], data[j]["multi_hot"])
        if rel == 'conflict':
            conflict_pairs.append((i, j, sim))
        elif rel == 'subset':
            subset_pairs.append((i, j, sim))
        else:
            identical_pairs.append((i, j, sim))

    print(f"\nPair classification:")
    print(f"  Identical labels: {len(identical_pairs)}")
    print(f"  Subset labels:    {len(subset_pairs)}")
    print(f"  Conflicting:      {len(conflict_pairs)}")

    # Build adjacency matrix for conflict pairs
    if not conflict_pairs:
        return [], conflict_pairs, subset_pairs, identical_pairs

    # Collect all indices involved in conflicts
    conflict_indices = set()
    for i, j, _ in conflict_pairs:
        conflict_indices.add(i)
        conflict_indices.add(j)

    # Map to dense indices
    idx_list = sorted(conflict_indices)
    idx_to_dense = {idx: dense for dense, idx in enumerate(idx_list)}
    dense_n = len(idx_list)

    # Build sparse adjacency
    rows, cols, vals = [], [], []
    for i, j, sim in conflict_pairs:
        di, dj = idx_to_dense[i], idx_to_dense[j]
        rows.extend([di, dj])
        cols.extend([dj, di])
        vals.extend([sim, sim])

    adj = csr_matrix((vals, (rows, cols)), shape=(dense_n, dense_n))
    n_components, component_labels = connected_components(adj, directed=False)

    # Group into clusters
    clusters = defaultdict(list)
    for dense_idx, comp_id in enumerate(component_labels):
        original_idx = idx_list[dense_idx]
        clusters[comp_id].append(original_idx)

    cluster_list = [indices for indices in clusters.values() if len(indices) > 1]
    print(f"  Conflict clusters: {len(cluster_list)} (total {sum(len(c) for c in cluster_list)} samples)")

    return cluster_list, conflict_pairs, subset_pairs, identical_pairs


def resolve_cluster_majority_vote(data, cluster_indices):
    """
    Resolve labels in a cluster using majority vote.

    For each label: if >50% of cluster members have it → keep, else → remove.
    Returns the resolved multi_hot vector.
    """
    n = len(cluster_indices)
    num_labels = len(data[cluster_indices[0]]["multi_hot"])
    label_counts = np.zeros(num_labels)

    for idx in cluster_indices:
        label_counts += np.array(data[idx]["multi_hot"])

    # Majority vote: >50% of cluster must agree
    resolved = (label_counts > n / 2).astype(int).tolist()
    return resolved


def resolve_subset_pairs(data, subset_pairs):
    """
    For subset pairs (A ⊂ B), keep the superset labels for both.
    Returns dict of {index: new_multi_hot}
    """
    updates = {}
    for i, j, sim in subset_pairs:
        a = set(k for k, v in enumerate(data[i]["multi_hot"]) if v == 1)
        b = set(k for k, v in enumerate(data[j]["multi_hot"]) if v == 1)

        if a.issubset(b):
            # B is superset, update A to match B
            updates[i] = data[j]["multi_hot"][:]
        else:
            # A is superset, update B to match A
            updates[j] = data[i]["multi_hot"][:]

    return updates


def clean_data(data, texts, args):
    """Main cleaning pipeline"""
    report = {
        "config": {
            "similarity_threshold": args.similarity_threshold,
            "data_path": args.data_path,
        },
        "statistics": {},
        "exact_duplicates": [],
        "conflict_clusters": [],
        "subset_resolutions": [],
        "removed_indices": [],
        "modified_indices": [],
    }

    # Step 1: Find exact duplicates
    print("\n=== Step 1: Exact Duplicates ===")
    dup_groups = find_exact_duplicates(data, texts)
    print(f"Found {len(dup_groups)} groups of exact duplicates")

    indices_to_remove = set()
    for text, indices in dup_groups.items():
        # Check if labels are consistent
        labels_set = set(tuple(data[idx]["multi_hot"]) for idx in indices)

        if len(labels_set) == 1:
            # Same labels → keep first, remove rest
            for idx in indices[1:]:
                indices_to_remove.add(idx)
            report["exact_duplicates"].append({
                "indices": indices,
                "action": "keep_first",
                "labels_consistent": True,
            })
        else:
            # Different labels for same text → will be handled as conflicts
            report["exact_duplicates"].append({
                "indices": indices,
                "action": "flagged_conflict",
                "labels_consistent": False,
                "labels": [data[idx]["multi_hot"] for idx in indices],
            })

    print(f"Removing {len(indices_to_remove)} exact duplicate copies")

    # Step 2: Find near-duplicates
    print("\n=== Step 2: Near-Duplicate Detection ===")
    similar_pairs = find_near_duplicates(texts, threshold=args.similarity_threshold)

    # Step 3: Classify and cluster
    print("\n=== Step 3: Conflict Analysis ===")
    clusters, conflict_pairs, subset_pairs, identical_pairs = build_conflict_clusters(data, similar_pairs)

    # Step 4: Resolve subset pairs
    print("\n=== Step 4: Resolve Subset Pairs ===")
    subset_updates = resolve_subset_pairs(data, subset_pairs)
    print(f"Updating {len(subset_updates)} samples to superset labels")
    report["subset_resolutions"] = [
        {"index": idx, "old_labels": data[idx]["multi_hot"], "new_labels": new_labels}
        for idx, new_labels in subset_updates.items()
    ]

    # Step 5: Resolve conflict clusters via majority vote
    print("\n=== Step 5: Resolve Conflict Clusters ===")
    cluster_updates = {}
    for cluster_idx, cluster_indices in enumerate(clusters):
        resolved_labels = resolve_cluster_majority_vote(data, cluster_indices)

        cluster_info = {
            "cluster_id": cluster_idx,
            "indices": cluster_indices,
            "session_ids": [data[idx].get("session_id", idx) for idx in cluster_indices],
            "original_labels": [data[idx]["multi_hot"] for idx in cluster_indices],
            "resolved_labels": resolved_labels,
        }

        if sum(resolved_labels) == 0:
            # No majority → remove all samples in cluster
            for idx in cluster_indices:
                indices_to_remove.add(idx)
            cluster_info["action"] = "removed_all"
            print(f"  Cluster {cluster_idx}: {len(cluster_indices)} samples → REMOVED (no majority)")
        else:
            # Apply majority vote
            for idx in cluster_indices:
                cluster_updates[idx] = resolved_labels
            cluster_info["action"] = "majority_vote"

        report["conflict_clusters"].append(cluster_info)

    print(f"Majority vote updates: {len(cluster_updates)} samples")
    print(f"Unresolvable removals: {len([c for c in report['conflict_clusters'] if c['action'] == 'removed_all'])} clusters")

    # Step 6: Apply changes
    print("\n=== Step 6: Apply Changes ===")
    cleaned_data = []
    modified_count = 0

    for i, item in enumerate(data):
        if i in indices_to_remove:
            continue

        new_item = item.copy()

        # Apply subset updates
        if i in subset_updates:
            new_item["multi_hot"] = subset_updates[i]
            new_item["label_names"] = [TOPICS[k] if k < len(TOPICS) else f"Label_{k}" for k, v in enumerate(new_item["multi_hot"]) if v == 1]
            modified_count += 1
            report["modified_indices"].append(i)

        # Apply cluster majority vote (overrides subset if both)
        if i in cluster_updates:
            new_item["multi_hot"] = cluster_updates[i]
            new_item["label_names"] = [TOPICS[k] if k < len(TOPICS) else f"Label_{k}" for k, v in enumerate(new_item["multi_hot"]) if v == 1]
            if i not in subset_updates:
                modified_count += 1
                report["modified_indices"].append(i)

        cleaned_data.append(new_item)

    # Statistics
    report["statistics"] = {
        "original_samples": len(data),
        "cleaned_samples": len(cleaned_data),
        "removed_samples": len(data) - len(cleaned_data),
        "modified_labels": modified_count,
        "exact_duplicate_groups": len(dup_groups),
        "near_duplicate_pairs": len(similar_pairs),
        "conflict_pairs": len(conflict_pairs),
        "subset_pairs": len(subset_pairs),
        "identical_pairs": len(identical_pairs),
        "conflict_clusters": len(clusters),
    }
    report["removed_indices"] = sorted(indices_to_remove)

    # Print summary
    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    for key, val in report["statistics"].items():
        print(f"  {key}: {val}")

    # Label distribution comparison
    num_labels = len(data[0]["multi_hot"])
    print("\nLabel distribution (original → cleaned):")
    orig_counts = np.zeros(num_labels)
    clean_counts = np.zeros(num_labels)
    for item in data:
        orig_counts += np.array(item["multi_hot"])
    for item in cleaned_data:
        clean_counts += np.array(item["multi_hot"])

    for i in range(num_labels):
        topic = TOPICS[i] if i < len(TOPICS) else f"Label_{i}"
        short = topic[:40] + "..." if len(topic) > 40 else topic
        print(f"  {i:2d}: {short:<45} {int(orig_counts[i]):>5} → {int(clean_counts[i]):>5}")

    return cleaned_data, report


def main():
    args = parse_args()

    # Load data
    data = load_data_file(args.data_path)

    # Preprocess texts
    print("Preprocessing texts...")
    texts = preprocess_texts(data)

    # Clean
    cleaned_data, report = clean_data(data, texts, args)

    if args.dry_run:
        print("\n[DRY RUN] No files saved.")
        return

    # Save cleaned data
    print(f"\nSaving cleaned data to: {args.output_path}")
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    # Save report
    print(f"Saving noise report to: {args.report_path}")
    with open(args.report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nDone!")


if __name__ == "__main__":
    main()
