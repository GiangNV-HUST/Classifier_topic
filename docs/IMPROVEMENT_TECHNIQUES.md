# 7 KỸ THUẬT BỔ SUNG ĐỂ CẢI THIỆN ĐỘ CHÍNH XÁC

> Tài liệu bổ sung cho [METHODS_DETAILED.md](METHODS_DETAILED.md)
>
> Phần này tổng hợp **7 kỹ thuật** có thể áp dụng lên BẤT KỲ phương pháp nào để tăng F1 thêm **0.03-0.08** mỗi kỹ thuật.
>
> Tích lũy: Áp dụng 4-5 kỹ thuật → **+0.10-0.15 F1 tổng cộng**

---

## MỤC LỤC

1. [Label Co-occurrence Graph (GCN)](#1-label-co-occurrence-graph-gcn)
2. [LLM-Powered Data Augmentation](#2-llm-powered-data-augmentation)
3. [Test-Time Augmentation (TTA)](#3-test-time-augmentation-tta)
4. [Confidence Calibration](#4-confidence-calibration)
5. [Per-Label Threshold Optimization](#5-per-label-threshold-optimization)
6. [Multi-Model Ensemble](#6-multi-model-ensemble)
7. [Active Learning](#7-active-learning)

---

## 1. Label Co-occurrence Graph (GCN)

### Vấn đề

Các phương pháp trước xử lý **21 labels độc lập**, không học quan hệ giữa các labels:

```
❌ Model hiện tại:
   P(CLDV | conversation) = 0.85
   P(Cước | conversation) = 0.45
   → Predict: [CLDV]  (miss Cước vì < 0.5)

✅ Với label correlation:
   "CLDV và Cước thường cùng xuất hiện (co-occur 68%)"
   → Nếu có CLDV (0.85), boost Cước từ 0.45 → 0.62
   → Predict: [CLDV, Cước] ✅
```

### Giải pháp: Label Co-occurrence GCN

```
┌──────────────────────────────────────────────────────────────────────────┐
│              LABEL CO-OCCURRENCE GRAPH                                   │
│                                                                          │
│  Bước 1: Xây dựng co-occurrence matrix từ training data                │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  Co-occur[CLDV, Cước] = count(samples có cả 2 labels) / N   │       │
│  │  Co-occur[CLDV, Báo_hỏng] = 0.45                            │       │
│  │  Co-occur[Đăng_ký, Khuyến_mại] = 0.72                       │       │
│  │  ...                                                          │       │
│  └──────────────────────────────────────────────────────────────┘       │
│                                                                          │
│  Bước 2: Xây dựng graph                                                │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │         CLDV ──0.68── Cước                                   │       │
│  │          │                                                    │       │
│  │         0.45                                                  │       │
│  │          │                                                    │       │
│  │      Báo_hỏng                                                │       │
│  │                                                               │       │
│  │    Đăng_ký ──0.72── Khuyến_mại                              │       │
│  └──────────────────────────────────────────────────────────────┘       │
│                                                                          │
│  Bước 3: GCN học label embeddings                                       │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  Label_embedding[i] = GCN(co-occurrence_graph)              │       │
│  │  → Các labels co-occur có embeddings gần nhau               │       │
│  └──────────────────────────────────────────────────────────────┘       │
│                                                                          │
│  Bước 4: Refine predictions                                             │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  Initial: P(CLDV)=0.85, P(Cước)=0.45                        │       │
│  │                                                               │       │
│  │  Refinement:                                                  │       │
│  │  P'(Cước) = α·P(Cước) + β·(P(CLDV) × Co[CLDV,Cước])       │       │
│  │           = 0.5×0.45 + 0.5×(0.85×0.68)                      │       │
│  │           = 0.225 + 0.289 = 0.514 > 0.5 → Predict ✅        │       │
│  └──────────────────────────────────────────────────────────────┘       │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Code Implementation

```python
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
import numpy as np

class LabelCorrelationGCN(nn.Module):
    """
    GCN-based label correlation modeling
    Ref: CoocNet (Applied Intelligence 2024), LACN (PLOS One 2024)
    """

    def __init__(self, num_labels=21, label_emb_dim=128):
        super().__init__()
        self.num_labels = num_labels

        # Label embeddings (learnable)
        self.label_embeddings = nn.Parameter(torch.randn(num_labels, label_emb_dim))

        # GCN layers
        self.gcn1 = GCNConv(label_emb_dim, label_emb_dim)
        self.gcn2 = GCNConv(label_emb_dim, label_emb_dim)

    def build_cooccurrence_graph(self, train_labels):
        """
        Xây dựng co-occurrence matrix từ training data

        Args:
            train_labels: [num_samples, num_labels] multi-hot

        Returns:
            edge_index: [2, num_edges]
            edge_weight: [num_edges]
        """
        # Co-occurrence matrix
        co_occur = np.zeros((self.num_labels, self.num_labels))

        for labels in train_labels:
            active_labels = np.where(labels == 1)[0]
            for i in active_labels:
                for j in active_labels:
                    if i != j:
                        co_occur[i, j] += 1

        # Normalize
        label_counts = train_labels.sum(axis=0)
        co_occur = co_occur / (label_counts[:, None] + 1e-8)

        # Threshold: chỉ giữ edges có co-occur > 0.3
        edge_list = []
        edge_weights = []

        for i in range(self.num_labels):
            for j in range(i+1, self.num_labels):
                if co_occur[i, j] > 0.3:
                    edge_list.append([i, j])
                    edge_list.append([j, i])  # Undirected
                    edge_weights.extend([co_occur[i, j], co_occur[j, i]])

        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)

        return edge_index, edge_weight

    def forward(self, edge_index, edge_weight):
        """
        GCN forward: học label representations từ graph

        Returns:
            refined_label_embs: [num_labels, label_emb_dim]
        """
        x = self.label_embeddings

        # GCN layer 1
        x = self.gcn1(x, edge_index, edge_weight)
        x = torch.relu(x)

        # GCN layer 2
        x = self.gcn2(x, edge_index, edge_weight)

        return x

    def refine_predictions(self, initial_probs, label_embs):
        """
        Refine predictions dựa trên label correlations

        Args:
            initial_probs: [batch, num_labels] initial predictions
            label_embs: [num_labels, emb_dim] từ GCN

        Returns:
            refined_probs: [batch, num_labels]
        """
        # Tính similarity giữa labels
        label_sim = torch.mm(label_embs, label_embs.t())  # [21, 21]
        label_sim = torch.sigmoid(label_sim)

        # Refine: P'(i) = α·P(i) + β·Σ_j P(j)×sim(i,j)
        alpha, beta = 0.6, 0.4

        # Weighted sum by label similarity
        refined = alpha * initial_probs + beta * torch.mm(initial_probs, label_sim)

        return refined


# ===== USAGE: Integrate vào bất kỳ model nào =====

class AnyModel_WithLabelCorrelation(nn.Module):
    def __init__(self, base_model, train_labels, num_labels=21):
        super().__init__()
        self.base_model = base_model  # PhoBERT, ViDeBERTa, SetFit, etc.
        self.label_gcn = LabelCorrelationGCN(num_labels)

        # Build graph 1 lần từ training data
        self.edge_index, self.edge_weight = \
            self.label_gcn.build_cooccurrence_graph(train_labels)

    def forward(self, x):
        # Base model prediction
        logits = self.base_model(x)
        probs = torch.sigmoid(logits)

        # GCN refine
        label_embs = self.label_gcn(self.edge_index, self.edge_weight)
        refined_probs = self.label_gcn.refine_predictions(probs, label_embs)

        return refined_probs
```

### Kết quả kỳ vọng

- **+0.03-0.05 F1** trên mọi base model
- Đặc biệt tốt khi labels có correlation mạnh (CLDV-Cước, Đăng_ký-Khuyến_mại)

### References
- [CoocNet - Applied Intelligence 2024](https://link.springer.com/article/10.1007/s10489-024-05379-0)
- [Label Attention and Correlation Networks - PLOS One 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441674/)
- [Hierarchical Contrastive Learning - Scientific Reports 2025](https://www.nature.com/articles/s41598-025-97597-w)

---

## 2. LLM-Powered Data Augmentation

### Vấn đề

1000 samples vẫn ít, đặc biệt cho labels hiếm (Chuyển nhượng: ~20 samples).

### Giải pháp: Dùng LLM tạo synthetic dialogues

```python
class DialogueAugmentor:
    """
    Dùng Qwen 2.5-7B local tạo synthetic conversations cho labels hiếm
    Ref: LLM-Assisted Data Augmentation Survey (Springer 2025)
    """

    def __init__(self, llm_client):
        self.llm = llm_client

    def augment_for_label(self, label_name: str, label_desc: str, num_samples: int = 50):
        """
        Tạo synthetic conversations cho 1 label cụ thể
        """

        prompt = f"""Tạo {num_samples} đoạn hội thoại tiếng Việt giữa Khách hàng và
Tư vấn viên VNPT về chủ đề "{label_name}" ({label_desc}).

Yêu cầu:
1. Mỗi hội thoại 3-6 turns
2. Khách hàng nói tự nhiên, có thể viết tắt, lỗi chính tả
3. Đa dạng về địa danh (Hà Nội, HCM, Đà Nẵng, Cần Thơ, Hải Phòng...)
4. Đa dạng về gói cước (100k, 200k, 300k, 500k, 1tr...)
5. Đa dạng về tình huống
6. Format: [1]Khach_hang: ... [2]Bot: ... [3]Tu_van_vien: ...

Ví dụ 1 cho "{label_name}":
[1]Khach_hang: ...
[2]Bot: ...
[3]Khach_hang: ...

Bây giờ tạo {num_samples} hội thoại khác nhau:"""

        response = self.llm.generate(prompt, max_tokens=5000)
        conversations = self._parse_conversations(response)
        return conversations

    def paraphrase_conversation(self, conversation: str):
        """
        Paraphrase conversation để tạo variants (giữ nguyên labels)
        """
        prompt = f"""Viết lại đoạn hội thoại sau bằng cách:
- Thay từ đồng nghĩa (chậm→lag, modem→cục phát wifi, internet→mạng)
- Đổi địa danh (Hà Nội→TP.HCM, quận Cầu Giấy→quận 1)
- Đổi gói cước (200k→300k, 50Mbps→100Mbps)
- Thêm/bớt filler words (dạ, ạ, vâng, ơi...)
- QUAN TRỌNG: Giữ nguyên ý nghĩa và các vấn đề khách hàng đề cập

Hội thoại gốc:
{conversation}

Hội thoại viết lại (khác về từ ngữ, giống về ý nghĩa):"""

        return self.llm.generate(prompt, temperature=0.7)

    def cross_contaminate(self, conv1: str, labels1: list,
                         conv2: str, labels2: list):
        """
        Kết hợp 2 conversations để tạo multi-label sample
        Labels mới = labels1 + labels2
        """
        prompt = f"""Kết hợp 2 đoạn hội thoại sau thành 1 đoạn TỰ NHIÊN,
khách hàng nói về CẢ HAI vấn đề trong cùng 1 cuộc gọi:

Hội thoại 1 (về {labels1}):
{conv1}

Hội thoại 2 (về {labels2}):
{conv2}

Yêu cầu:
- Ghép tự nhiên, không cứng nhắc
- Khách có thể chuyển đề trong cùng 1 turn
- Ví dụ: "À mà cho em hỏi thêm..." để chuyển sang vấn đề thứ 2

Hội thoại kết hợp:"""

        return self.llm.generate(prompt)


# ===== USAGE =====
augmentor = DialogueAugmentor(qwen_local_client)

# Strategy 1: Tăng data cho labels hiếm
rare_labels = {
    "Chuyển nhượng": "chuyển chủ hợp đồng",
    "Tạm dừng": "tạm ngưng dịch vụ",
    "Khôi phục": "mở lại dịch vụ đã tạm dừng",
    "Thanh lý": "kết thúc hợp đồng"
}

for label_name, label_desc in rare_labels.items():
    synthetic = augmentor.augment_for_label(label_name, label_desc, num_samples=100)
    print(f"Generated {len(synthetic)} samples for {label_name}")
    # → 100 samples mới cho mỗi label hiếm
    # → Tổng cộng +400 samples

# Strategy 2: Paraphrase existing data (2x data)
augmented_data = []
for item in existing_1000_samples:
    original = item['conversation']
    variant = augmentor.paraphrase_conversation(original)

    augmented_data.append({
        'conversation': original,
        'labels': item['labels']
    })
    augmented_data.append({
        'conversation': variant,
        'labels': item['labels']  # Same labels
    })
# → Tăng từ 1000 lên 2000 samples

# Strategy 3: Cross-contaminate để tạo multi-label
multi_label_samples = []
single_label_samples = [s for s in existing_data if s['num_labels'] == 1]

for i in range(500):
    conv1_data = random.choice(single_label_samples)
    conv2_data = random.choice(single_label_samples)

    if conv1_data['labels'][0] != conv2_data['labels'][0]:  # Khác labels
        combined = augmentor.cross_contaminate(
            conv1_data['conversation'], conv1_data['labels'],
            conv2_data['conversation'], conv2_data['labels']
        )
        multi_label_samples.append({
            'conversation': combined,
            'labels': conv1_data['labels'] + conv2_data['labels']
        })
# → +500 multi-label samples

# FINAL: 1000 original + 1000 paraphrased + 400 rare + 500 multi = 2900 samples
```

### Quality Control cho Synthetic Data

```python
class SyntheticDataFilter:
    """
    Filter synthetic data chất lượng thấp
    """

    def __init__(self, quality_model):
        self.quality_model = quality_model

    def filter_low_quality(self, synthetic_samples):
        """
        Loại bỏ samples chất lượng thấp
        """
        filtered = []

        for sample in synthetic_samples:
            # Check 1: Conversation có structure hợp lệ?
            if not self._valid_structure(sample['conversation']):
                continue

            # Check 2: Có quá ngắn/dài?
            if not (50 < len(sample['conversation']) < 1000):
                continue

            # Check 3: Có duplicate với training data?
            if self._is_near_duplicate(sample, filtered):
                continue

            # Check 4: Quality score từ model
            quality_score = self.quality_model.score(sample)
            if quality_score > 0.7:
                filtered.append(sample)

        return filtered
```

### Kết quả kỳ vọng

- **+0.04-0.07 F1**, đặc biệt cho labels hiếm
- Recall tăng mạnh cho rare labels: +0.10-0.15

### References
- [Text Data Augmentation LLM Survey - Springer 2025](https://link.springer.com/article/10.1007/s10462-025-11405-5)
- [LLM-Assisted Dialogue Augmentation - Computational Linguistics 2024](https://direct.mit.edu/coli/article/50/3/867/120014)
- [Synthetic Data Generation with LLMs - arXiv 2025](https://arxiv.org/html/2503.14023v2)

---

## 3. Test-Time Augmentation (TTA)

### Concept

Augment conversation **lúc inference**, predict nhiều lần, aggregate kết quả.

```python
class TestTimeAugmentor:
    """
    TTA cho dialogue classification
    Ref: STTA (PMC 2024), BayTTA (2024)
    """

    def __init__(self, model):
        self.model = model

    def augment_at_test(self, conversation: str, num_augments=5):
        """
        Tạo 5 variants của conversation
        """
        variants = [conversation]  # Original

        # Aug 1: Shuffle independent turns (nếu Bot không chứa thông tin quan trọng)
        variants.append(self._reorder_bot_turns(conversation))

        # Aug 2: Synonym replacement
        variants.append(self._synonym_replace(conversation))

        # Aug 3: Remove filler words
        variants.append(self._remove_fillers(conversation))

        # Aug 4: Add minor typos then correct
        variants.append(self._typo_augment(conversation))

        # Aug 5: Paraphrase nhẹ
        variants.append(self._light_paraphrase(conversation))

        return variants[:num_augments]

    def _synonym_replace(self, text: str) -> str:
        """Thay từ đồng nghĩa"""
        synonyms = {
            "chậm": ["lag", "giật", "ì", "rùa bò"],
            "hỏng": ["hư", "chết", "die", "tịt"],
            "cao": ["đắt", "mắc", "khủng"],
            "yếu": ["kém", "tệ", "dở"],
            "mạng": ["internet", "net", "wifi"],
        }

        for original, syns in synonyms.items():
            if original in text.lower():
                text = text.replace(original, random.choice(syns))

        return text

    def _remove_fillers(self, text: str) -> str:
        """Bỏ filler words"""
        fillers = ["dạ", "ạ", "vâng", "ừ", "à", "ơi"]
        for filler in fillers:
            text = text.replace(f" {filler} ", " ")
            text = text.replace(f" {filler},", ",")
        return text

    def predict_with_tta(self, conversation: str, aggregation='weighted'):
        """
        Predict với TTA, aggregate kết quả
        """
        variants = self.augment_at_test(conversation)

        all_probs = []
        all_confidences = []

        for variant in variants:
            probs = self.model.predict_proba(variant)
            all_probs.append(probs)

            # Confidence estimation
            conf = self._estimate_confidence(probs)
            all_confidences.append(conf)

        # Aggregation strategies
        if aggregation == 'mean':
            final_probs = np.mean(all_probs, axis=0)

        elif aggregation == 'weighted':
            weights = np.array(all_confidences) / sum(all_confidences)
            final_probs = np.average(all_probs, axis=0, weights=weights)

        elif aggregation == 'vote':
            # Majority vote
            preds = [(p > 0.5).astype(int) for p in all_probs]
            final_probs = np.mean(preds, axis=0)

        return final_probs

    def _estimate_confidence(self, probs):
        """Ước lượng confidence từ probabilities"""
        # Method 1: Max probability
        # conf = np.max(probs)

        # Method 2: Entropy
        entropy = -np.sum(probs * np.log(probs + 1e-8) +
                         (1-probs) * np.log(1-probs + 1e-8))
        max_entropy = 21 * np.log(2)
        conf = 1 - (entropy / max_entropy)

        return conf
```

### Kết quả kỳ vọng

- **+0.02-0.04 F1**
- Trade-off: latency tăng 5x (50ms → 250ms hoặc 3s → 15s)
- Chỉ áp dụng khi latency không quan trọng (offline evaluation, batch processing)

### References
- [STTA - PMC 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773867/)
- [Test-Time Augmentation Methods - ScienceDirect 2023](https://www.sciencedirect.com/science/article/abs/pii/S0020025523007338)

---

## 4. Confidence Calibration

### Vấn đề

Model overconfident hoặc underconfident:

```
❌ Predict: P(CLDV)=0.99 nhưng thực tế sai (overconfident)
❌ Predict: P(Cước)=0.52 nhưng thực tế rất đúng (underconfident)

→ Confidence không phản ánh accuracy thực tế
→ Threshold optimization bị sai
```

### Giải pháp: Temperature Scaling

```python
class TemperatureScaling(nn.Module):
    """
    Calibrate confidence bằng temperature parameter
    Ref: Deep Ensemble Calibration (MDPI 2024)
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        """
        Scale logits by temperature

        T > 1: soften probabilities (giảm overconfidence)
        T < 1: sharpen probabilities (tăng confidence)
        """
        return logits / self.temperature

    def fit(self, val_logits, val_labels):
        """
        Học temperature parameter từ validation set để minimize NLL
        """
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def eval():
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                self.forward(val_logits), val_labels
            )
            loss.backward()
            return loss

        optimizer.step(eval)
        print(f"Optimal temperature: {self.temperature.item():.3f}")

# ===== USAGE =====
# Sau khi train model:
temp_scaler = TemperatureScaling()

# Collect validation logits
val_logits_all = []
val_labels_all = []
with torch.no_grad():
    for batch in val_loader:
        logits = model(batch['input_ids'], batch['attention_mask'])
        val_logits_all.append(logits)
        val_labels_all.append(batch['labels'])

val_logits = torch.cat(val_logits_all)
val_labels = torch.cat(val_labels_all)

# Fit temperature
temp_scaler.fit(val_logits, val_labels)

# Lúc inference:
with torch.no_grad():
    logits = model(test_input_ids, test_attention_mask)
    calibrated_logits = temp_scaler(logits)
    probs = torch.sigmoid(calibrated_logits)
```

### Evaluate Calibration

```python
def expected_calibration_error(probs, labels, n_bins=10):
    """
    ECE (Expected Calibration Error)
    Đo lường sự khác biệt giữa confidence và accuracy
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs > bin_lower) & (probs <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = (labels[in_bin] == (probs[in_bin] > 0.5)).mean()
            avg_confidence_in_bin = probs[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece

# Before calibration
ece_before = expected_calibration_error(raw_probs, labels)
print(f"ECE before: {ece_before:.4f}")

# After calibration
ece_after = expected_calibration_error(calibrated_probs, labels)
print(f"ECE after: {ece_after:.4f}")  # Should be lower
```

### Kết quả kỳ vọng

- **+0.01-0.03 F1** (tăng nhỏ nhưng quan trọng)
- ECE giảm: 0.15 → 0.05
- Đặc biệt quan trọng cho threshold optimization và hybrid routing

### References
- [Deep Neural Network Confidence Calibration - MDPI 2024](https://www.mdpi.com/2079-9292/13/3/503)
- [Confidence Calibration Survey - TechRxiv 2024](https://www.techrxiv.org/users/782791/articles/938024)

---

## 5. Per-Label Threshold Optimization

### Vấn đề

Dùng threshold **0.5 cho TẤT CẢ labels** là không tối ưu vì:
- Labels hiếm cần threshold thấp hơn (0.3)
- Labels dễ cần threshold cao hơn (0.6)

```python
class PerLabelThresholdOptimizer:
    """
    Tìm threshold tối ưu cho TỪNG label trên validation set
    """

    def __init__(self, num_labels=21):
        self.thresholds = np.full(num_labels, 0.5)

    def optimize(self, val_probs, val_labels, metric='f1', search_range=(0.1, 0.9, 0.05)):
        """
        Grid search threshold cho mỗi label

        Args:
            val_probs: [num_samples, num_labels]
            val_labels: [num_samples, num_labels] ground truth
            metric: 'f1', 'precision', 'recall'
            search_range: (min, max, step)
        """
        best_thresholds = []

        for i in range(self.num_labels):
            best_thresh = 0.5
            best_score = 0

            for thresh in np.arange(*search_range):
                preds = (val_probs[:, i] > thresh).astype(int)

                # Tính metric cho label này
                if metric == 'f1':
                    score = f1_score(val_labels[:, i], preds, zero_division=0)
                elif metric == 'precision':
                    score = precision_score(val_labels[:, i], preds, zero_division=0)
                elif metric == 'recall':
                    score = recall_score(val_labels[:, i], preds, zero_division=0)

                if score > best_score:
                    best_score = score
                    best_thresh = thresh

            self.thresholds[i] = best_thresh
            print(f"Label {i+1}: threshold={best_thresh:.2f}, {metric}={best_score:.3f}")

        return self.thresholds

    def predict(self, probs):
        """
        Apply per-label thresholds
        """
        preds = np.zeros_like(probs)
        for i in range(len(self.thresholds)):
            preds[:, i] = (probs[:, i] > self.thresholds[i]).astype(int)
        return preds


# ===== USAGE =====
# 1. Collect validation probabilities
val_probs_all = []
val_labels_all = []

model.eval()
with torch.no_grad():
    for batch in val_loader:
        probs = model.predict_proba(batch)
        val_probs_all.append(probs)
        val_labels_all.append(batch['labels'].numpy())

val_probs = np.vstack(val_probs_all)
val_labels = np.vstack(val_labels_all)

# 2. Optimize thresholds
threshold_opt = PerLabelThresholdOptimizer(num_labels=21)
optimal_thresholds = threshold_opt.optimize(val_probs, val_labels, metric='f1')

# 3. Test inference
test_probs = model.predict_proba(test_data)
test_preds = threshold_opt.predict(test_probs)

# 4. Evaluate
f1_default = f1_score(test_labels, (test_probs > 0.5).astype(int), average='micro')
f1_optimized = f1_score(test_labels, test_preds, average='micro')

print(f"F1 with default threshold (0.5): {f1_default:.4f}")
print(f"F1 with optimized thresholds:     {f1_optimized:.4f}")
print(f"Improvement: +{f1_optimized - f1_default:.4f}")
```

### Advanced: Class-Balanced Threshold

```python
def class_balanced_threshold(val_probs, val_labels, target_precision=0.8):
    """
    Tìm threshold để đạt target precision cho mỗi label
    Hữu ích khi cần precision cao hơn recall
    """
    thresholds = []

    for i in range(val_labels.shape[1]):
        for thresh in np.arange(0.1, 0.95, 0.05):
            preds = (val_probs[:, i] > thresh).astype(int)
            prec = precision_score(val_labels[:, i], preds, zero_division=0)

            if prec >= target_precision:
                thresholds.append(thresh)
                break
        else:
            thresholds.append(0.5)  # Fallback

    return np.array(thresholds)
```

### Kết quả kỳ vọng

- **+0.03-0.06 F1** (quan trọng nhất cho imbalanced labels)
- F1 micro thường tăng nhiều hơn F1 macro

---

## 6. Multi-Model Ensemble

### Concept

Ensemble models với **kiến trúc khác nhau hoàn toàn** tốt hơn ensemble cùng kiến trúc.

```python
class DiverseEnsemble:
    """
    Ensemble 3-5 models khác nhau hoàn toàn
    """

    def __init__(self, models_config):
        """
        Args:
            models_config: [
                {"type": "videberta", "weight": 0.3},
                {"type": "setfit", "weight": 0.3},
                {"type": "qwen_zeroshot", "weight": 0.4}
            ]
        """
        self.models = []
        self.weights = []

        for config in models_config:
            model = self._load_model(config['type'])
            self.models.append(model)
            self.weights.append(config['weight'])

    def predict(self, conversation):
        """
        Weighted voting với confidence
        """
        all_probs = []

        for model in self.models:
            probs = model.predict_proba(conversation)
            all_probs.append(probs)

        # Weighted average
        weighted_probs = np.average(all_probs, axis=0, weights=self.weights)

        return weighted_probs

    def predict_with_adaptive_weights(self, conversation):
        """
        Dynamic weighting dựa trên confidence của từng model
        """
        all_probs = []
        all_confidences = []

        for model in self.models:
            probs = model.predict_proba(conversation)
            conf = self._estimate_confidence(probs)

            all_probs.append(probs)
            all_confidences.append(conf)

        # Normalize confidences to weights
        dynamic_weights = np.array(all_confidences) / sum(all_confidences)

        # Weighted average
        final_probs = np.average(all_probs, axis=0, weights=dynamic_weights)

        return final_probs

    def _estimate_confidence(self, probs):
        """
        Confidence estimation
        """
        # Method: Tính độ chắc chắn dựa trên khoảng cách từ 0.5
        confidence = np.mean(np.abs(probs - 0.5)) * 2
        return confidence
```

### Diversity Metrics

```python
def ensemble_diversity(models, val_data):
    """
    Đo diversity giữa các models
    Diversity cao → ensemble hiệu quả hơn
    """
    all_preds = []

    for model in models:
        preds = model.predict(val_data)
        all_preds.append(preds)

    # Pairwise disagreement rate
    disagreements = []
    for i in range(len(models)):
        for j in range(i+1, len(models)):
            disagreement = (all_preds[i] != all_preds[j]).mean()
            disagreements.append(disagreement)

    avg_disagreement = np.mean(disagreements)
    print(f"Average pairwise disagreement: {avg_disagreement:.3f}")

    # Diversity > 0.2 là tốt cho ensemble
    return avg_disagreement
```

### Kết quả kỳ vọng

- **+0.04-0.08 F1** (lớn nhất trong 7 kỹ thuật)
- Trade-off: complexity, latency, VRAM

---

## 7. Active Learning

### Concept

Model tự identify **samples khó**, yêu cầu human re-label hoặc verify.

```python
class ActiveLearner:
    """
    Identify samples cần human review
    """

    def identify_hard_samples(self, model, unlabeled_data, budget=100):
        """
        Tìm samples mà model không confident

        Args:
            unlabeled_data: Conversations chưa có labels hoặc cần verify
            budget: Số samples muốn human label
        """
        hard_samples = []

        for conv in unlabeled_data:
            probs = model.predict_proba(conv)

            # Uncertainty measures
            entropy = self._entropy(probs)
            max_prob = np.max(probs)
            margin = self._margin(probs)
            num_near_threshold = np.sum((probs > 0.4) & (probs < 0.6))

            # Uncertainty score (combine multiple measures)
            uncertainty = (
                0.4 * (entropy / np.log(2)) +  # Normalized entropy
                0.3 * (1 - max_prob) +         # Low max prob
                0.3 * (1 / (margin + 0.01))    # Small margin
            )

            hard_samples.append({
                'conversation': conv,
                'probs': probs,
                'uncertainty': uncertainty,
                'num_near_threshold': num_near_threshold
            })

        # Sort by uncertainty
        hard_samples.sort(key=lambda x: x['uncertainty'], reverse=True)

        return hard_samples[:budget]

    def _entropy(self, probs):
        """Shannon entropy"""
        return -np.sum(probs * np.log(probs + 1e-8) +
                      (1-probs) * np.log(1-probs + 1e-8))

    def _margin(self, probs):
        """Margin between top-2 probabilities"""
        sorted_probs = np.sort(probs)
        return sorted_probs[-1] - sorted_probs[-2]


# ===== USAGE =====
active_learner = ActiveLearner()

# Round 1: Train model với 1000 samples
model.train(initial_1000_samples)

# Round 2: Identify hard samples từ unlabeled pool
unlabeled_pool = load_unlabeled_conversations(10000)  # 10K unlabeled
hard_samples = active_learner.identify_hard_samples(model, unlabeled_pool, budget=200)

# Round 3: Human labels top-200 hard samples
human_labeled = send_to_annotation(hard_samples)

# Round 4: Retrain với 1000 + 200 = 1200 samples
model.train(initial_1000_samples + human_labeled)

# → F1 tăng nhiều hơn là random chọn 200 samples để label
```

### Label Disagreement Detection

```python
def detect_label_disagreements(model, labeled_data, threshold=0.3):
    """
    Tìm samples mà model disagree mạnh với human labels
    → Có thể human label sai hoặc conversation ambiguous
    """
    disagreements = []

    for item in labeled_data:
        pred_probs = model.predict_proba(item['conversation'])
        true_labels = item['multi_hot']

        # Tính disagreement
        disagreement_score = np.mean(np.abs(pred_probs - true_labels))

        if disagreement_score > threshold:
            disagreements.append({
                'conversation': item['conversation'],
                'human_labels': item['labels_1based'],
                'model_probs': pred_probs,
                'disagreement': disagreement_score
            })

    return disagreements
```

### Kết quả kỳ vọng

- **+0.02-0.05 F1** (với budget 200 samples)
- Cost-effective: tăng F1 nhiều hơn random sampling 2-3x

---

## TỔNG KẾT 7 KỸ THUẬT

| # | Kỹ thuật | F1 Gain | Complexity | Training Cost | Inference Cost | Khi nào áp dụng |
|---|----------|---------|------------|---------------|----------------|-----------------|
| 1 | Label Co-occurrence GCN | +0.03-0.05 | TB | +20% train time | +5ms | Khi labels có correlation mạnh |
| 2 | LLM Data Augmentation | +0.04-0.07 | TB | +1-2 giờ tạo data | Không | Khi data < 2000, labels hiếm |
| 3 | Test-Time Augmentation | +0.02-0.04 | Thấp | Không | +5x latency | Offline evaluation, batch |
| 4 | Confidence Calibration | +0.01-0.03 | Thấp | 1 phút | +1ms | Luôn áp dụng |
| 5 | Per-Label Threshold | +0.03-0.06 | Thấp | 5 phút | Không | Luôn áp dụng |
| 6 | Diverse Ensemble | +0.04-0.08 | Cao | 3x train time | 3x latency | Khi cần F1 tối đa |
| 7 | Active Learning | +0.02-0.05 | TB | Human labeling | Không | Khi có budget label |

### Tích lũy kỳ vọng

```
Baseline (ví dụ ViDeBERTa):                    F1 = 0.84
+ Label Co-occurrence GCN:                     F1 = 0.87 (+0.03)
+ LLM Data Augmentation (2000 samples):        F1 = 0.92 (+0.05)
+ Confidence Calibration:                      F1 = 0.93 (+0.01)
+ Per-Label Threshold Optimization:            F1 = 0.96 (+0.03)
+ Diverse Ensemble (3 models):                 F1 = 0.99 (+0.03)
────────────────────────────────────────────────────────────────
TOTAL IMPROVEMENT:                             +0.15 F1
```

**Lưu ý**: Các kỹ thuật không hoàn toàn additive (có overlap), nhưng 4-5 kỹ thuật kết hợp thường đạt +0.10-0.15 F1.

### Khuyến nghị ưu tiên

1. **Luôn làm** (cost thấp, hiệu quả cao):
   - Per-Label Threshold Optimization
   - Confidence Calibration

2. **Nên làm** (ROI tốt):
   - Label Co-occurrence GCN
   - LLM Data Augmentation (cho labels hiếm)

3. **Làm khi cần F1 tối đa** (cost cao):
   - Diverse Ensemble
   - Test-Time Augmentation

4. **Làm khi có budget**:
   - Active Learning (nếu có human annotators)

---

*Tài liệu chi tiết 7 kỹ thuật cải thiện độ chính xác cho multi-label dialogue classification.*
*Áp dụng được cho tất cả 15 phương pháp trong METHODS_DETAILED.md.*
*Cập nhật: 04/02/2026*
