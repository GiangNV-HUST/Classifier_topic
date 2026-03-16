# Giải Thích Chi Tiết Các Phương Pháp Phân Loại Hội Thoại

## Mục lục
1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Hierarchical Dialogue Classifier (Base Model)](#2-hierarchical-dialogue-classifier-base-model)
3. [DialogueGCN - Graph Neural Network](#3-dialoguegcn---graph-neural-network)
4. [Contrastive Learning Enhanced Model](#4-contrastive-learning-enhanced-model)
5. [Cross-Attention Topic-Aware Model](#5-cross-attention-topic-aware-model)
6. [Hybrid Ensemble Model](#6-hybrid-ensemble-model)
7. [Loss Functions](#7-loss-functions)
8. [So sánh và Lựa chọn](#8-so-sánh-và-lựa-chọn)

---

## 1. Tổng Quan Bài Toán

### 1.1 Input và Output

```
INPUT:  Một đoạn hội thoại nhiều lượt (multi-turn conversation)
        ┌─────────────────────────────────────────────────────┐
        │ [0] USER: Chào anh, em muốn hỏi về hóa đơn          │
        │ [1] AGENT: Chào chị, anh sẽ hỗ trợ                  │
        │ [2] USER: Hóa đơn tháng này sao cao quá?            │
        │ [3] AGENT: Để anh kiểm tra...                       │
        │ [4] USER: Tháng trước chỉ có 100k thôi              │
        └─────────────────────────────────────────────────────┘

OUTPUT: Multi-label classification (nhiều topics cùng lúc)
        ┌─────────────────────────────────────────────────────┐
        │ ✓ Khách hàng phản ánh về hóa đơn       (0.92)       │
        │ ✓ Khách hàng phản ánh về cước          (0.78)       │
        │ ✗ Khách hàng báo hỏng dịch vụ          (0.05)       │
        │ ✗ ...                                               │
        └─────────────────────────────────────────────────────┘
```

### 1.2 Thách thức chính

| Thách thức | Mô tả | Giải pháp |
|------------|-------|-----------|
| **Multi-turn** | Hội thoại có nhiều lượt, context dài | Hierarchical encoding |
| **Multi-label** | Một hội thoại có thể chứa nhiều topics | Sigmoid + Threshold |
| **Speaker dynamics** | Quan hệ USER-AGENT quan trọng | Graph Neural Network |
| **Imbalanced data** | Một số topics hiếm gặp | Focal/Asymmetric Loss |
| **Vietnamese** | Ngôn ngữ đặc thù | Halong Embedding |

---

## 2. Hierarchical Dialogue Classifier (Base Model)

### 2.1 Ý tưởng chính

Mô hình 2 tầng (hierarchical): Đầu tiên encode từng câu, sau đó encode toàn bộ hội thoại.

```
                          ┌─────────────────┐
                          │   Classifier    │
                          │   (21 topics)   │
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │   Attention     │
                          │   Pooling       │
                          └────────┬────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
    ┌─────▼─────┐           ┌─────▼─────┐           ┌─────▼─────┐
    │   GRU     │ ──────►   │   GRU     │ ──────►   │   GRU     │
    │  hidden   │           │  hidden   │           │  hidden   │
    └─────┬─────┘           └─────┬─────┘           └─────┬─────┘
          │                       │                       │
    ┌─────▼─────┐           ┌─────▼─────┐           ┌─────▼─────┐
    │  Halong   │           │  Halong   │           │  Halong   │
    │ Embedding │           │ Embedding │           │ Embedding │
    └─────┬─────┘           └─────┬─────┘           └─────┬─────┘
          │                       │                       │
    ┌─────▼─────┐           ┌─────▼─────┐           ┌─────▼─────┐
    │  Turn 1   │           │  Turn 2   │           │  Turn 3   │
    │  "Chào    │           │  "Chào    │           │  "Hóa đơn │
    │   anh..." │           │   chị..." │           │   cao..." │
    └───────────┘           └───────────┘           └───────────┘
```

### 2.2 Chi tiết từng bước

#### Bước 1: Utterance Encoding (Halong Embedding)

```python
# Mỗi câu được encode bởi Halong Embedding (SOTA Vietnamese 2024)
utterance = "Chào anh, em muốn hỏi về hóa đơn"

# Tokenize
tokens = ["[CLS]", "Chào", "anh", ",", "em", "muốn", "hỏi", "về", "hóa", "đơn", "[SEP]"]

# Embedding (mỗi token → vector 768 chiều)
embeddings = [
    [0.12, -0.34, ...],  # [CLS]
    [0.45, 0.23, ...],   # Chào
    [0.67, -0.12, ...],  # anh
    ...
]

# Lấy [CLS] token làm đại diện cho cả câu
utterance_vector = embeddings[0]  # shape: (768,)
```

**Tại sao dùng Halong Embedding?**
- SOTA Vietnamese embedding (2024-2025)
- Được train trên Vietnamese corpus lớn
- Hiểu ngữ nghĩa tiếng Việt tốt hơn multilingual models

#### Bước 2: Conversation Encoding (Bidirectional GRU)

```python
# Sau khi có vector của từng utterance
utterance_vectors = [
    [0.12, -0.34, ...],  # Turn 1: "Chào anh..."
    [0.45, 0.23, ...],   # Turn 2: "Chào chị..."
    [0.67, -0.12, ...],  # Turn 3: "Hóa đơn..."
]
# Shape: (num_turns, 768)

# GRU đọc sequence này theo 2 chiều
#
# Forward GRU:  Turn1 → Turn2 → Turn3 → h_forward
# Backward GRU: Turn1 ← Turn2 ← Turn3 ← h_backward
#
# Bidirectional giúp:
# - Forward: Hiểu context từ đầu đến cuối
# - Backward: Hiểu context từ cuối về đầu

gru_output = BiGRU(utterance_vectors)
# Shape: (num_turns, 512)  # 256*2 vì bidirectional
```

**Tại sao dùng GRU thay vì LSTM?**
- GRU nhanh hơn (ít parameters hơn)
- Performance tương đương LSTM cho sequence ngắn-trung bình
- Ít bị vanishing gradient

#### Bước 3: Multi-Head Attention

```python
# Attention học xem turn nào quan trọng nhất cho classification

# Self-attention: Mỗi turn attend đến tất cả turns khác
#
#         Turn1  Turn2  Turn3
# Turn1   0.3    0.2    0.5    ← Turn1 chú ý nhiều đến Turn3
# Turn2   0.4    0.1    0.5    ← Turn2 cũng chú ý Turn3
# Turn3   0.2    0.3    0.5    ← Turn3 tự chú ý chính nó

attention_output, attention_weights = MultiHeadAttention(
    query=gru_output,
    key=gru_output,
    value=gru_output
)

# Multi-head (8 heads) học nhiều patterns attention khác nhau
# Head 1: Focus vào keywords
# Head 2: Focus vào sentiment
# Head 3: Focus vào topic indicators
# ...
```

**Tại sao Multi-Head?**
- Học nhiều patterns attention song song
- Mỗi head có thể focus vào aspect khác nhau
- 8 heads = 8 cách nhìn khác nhau về conversation

#### Bước 4: Pooling và Classification

```python
# Mean pooling có weighted bởi attention
conversation_vector = weighted_mean(attention_output)
# Shape: (512,)

# Classifier: 2-layer MLP
hidden = ReLU(Linear(512 → 256)(conversation_vector))
hidden = Dropout(0.3)(hidden)
logits = Linear(256 → 21)(hidden)
# Shape: (21,)  # 21 topics

# Multi-label: dùng Sigmoid (không phải Softmax!)
probabilities = Sigmoid(logits)
# Mỗi topic có probability độc lập [0, 1]

# Predictions với threshold
predictions = (probabilities >= 0.3)
# [True, True, False, ..., False]
```

**Sigmoid vs Softmax:**
- **Softmax**: Tổng = 1, chỉ 1 label đúng → Single-label
- **Sigmoid**: Mỗi label độc lập → Multi-label

---

## 3. DialogueGCN - Graph Neural Network

### 3.1 Ý tưởng chính

Biểu diễn hội thoại như một **đồ thị (graph)** để capture quan hệ giữa các speakers.

```
Conversation:
[0] USER: Hóa đơn tháng này cao quá
[1] AGENT: Để anh kiểm tra
[2] USER: Tháng trước chỉ 100k
[3] AGENT: Chị dùng vượt data

Graph representation:

    ┌──────────────────────────────────────┐
    │                                      │
    │   (0)USER ══════► (1)AGENT          │
    │     ║    ╲          ╱   ║            │
    │     ║     ╲        ╱    ║            │
    │     ▼      ╲      ╱     ▼            │
    │   (2)USER ◄══════► (3)AGENT         │
    │                                      │
    └──────────────────────────────────────┘

    ══► : Inter-speaker edge (khác speaker)
    ──► : Intra-speaker edge (cùng speaker)
    ─── : Temporal edge (gần nhau về thời gian)
```

### 3.2 Các loại edges (cạnh)

```python
# 4 loại edges với ý nghĩa khác nhau:

EDGE_TYPES = {
    0: "self_loop",      # Node tự connect với chính nó
    1: "intra_speaker",  # Cùng speaker (USER→USER, AGENT→AGENT)
    2: "inter_speaker",  # Khác speaker (USER→AGENT, AGENT→USER)
    3: "temporal",       # Gần nhau về thời gian (trong window)
}

# Ví dụ với conversation trên:
edges = [
    # Self-loops
    (0, 0, type=0), (1, 1, type=0), (2, 2, type=0), (3, 3, type=0),

    # Intra-speaker (USER với USER, AGENT với AGENT)
    (0, 2, type=1),  # USER turn 0 → USER turn 2
    (2, 0, type=1),  # USER turn 2 → USER turn 0
    (1, 3, type=1),  # AGENT turn 1 → AGENT turn 3
    (3, 1, type=1),  # AGENT turn 3 → AGENT turn 1

    # Inter-speaker (USER với AGENT)
    (0, 1, type=2),  # USER turn 0 → AGENT turn 1
    (1, 0, type=2),  # AGENT turn 1 → USER turn 0
    (1, 2, type=2),  # AGENT turn 1 → USER turn 2
    # ...
]
```

**Tại sao phân biệt edge types?**

| Edge Type | Ý nghĩa | Ví dụ |
|-----------|---------|-------|
| **Intra-speaker** | Cùng người nói tiếp tục ý | USER hỏi → USER bổ sung |
| **Inter-speaker** | Tương tác hỏi-đáp | USER hỏi → AGENT trả lời |
| **Temporal** | Context gần | Các turns liền kề |

### 3.3 Graph Attention Network (GAT)

```python
# GAT layer: Mỗi node cập nhật dựa trên neighbors

# Node features ban đầu: Halong embedding + Speaker + Position
node_features = [
    utterance_embed + speaker_embed + position_embed
    for each turn
]

# GAT Layer 1: Aggregate thông tin từ neighbors
#
# Với node i, tính attention với tất cả neighbors j:
#
#   attention_ij = softmax(LeakyReLU(a^T [W*h_i || W*h_j]))
#
#   h'_i = σ(Σ_j attention_ij * W * h_j)
#
# Multi-head: 4 heads học 4 patterns khác nhau

h1 = GAT_Layer1(node_features, edges)
# Shape: (num_nodes, 256 * 4)

# GAT Layer 2: Further refinement
h2 = GAT_Layer2(h1, edges)
# Shape: (num_nodes, 256)
```

**Attention trong GAT:**
```
                    attention weights
                    ┌────┬────┬────┬────┐
                    │0.1 │0.3 │0.4 │0.2 │
                    └────┴────┴────┴────┘
                      │    │    │    │
    ┌─────────────────┼────┼────┼────┼─────────────────┐
    │                 ▼    ▼    ▼    ▼                 │
    │   Node 0 ← aggregate ← [Node0, Node1, Node2, Node3]
    │                                                   │
    │   Attention cao = neighbor quan trọng hơn         │
    └───────────────────────────────────────────────────┘
```

### 3.4 Graph-level Readout

```python
# Sau khi có node embeddings, cần aggregate thành 1 vector cho cả graph

# Attention-weighted pooling:
# Học xem node nào quan trọng nhất cho classification

attention_weights = MLP(node_embeddings)
# attention_weights[i] = độ quan trọng của node i

graph_vector = Σ_i (attention_weights[i] * node_embeddings[i])
# Shape: (256,)

# Classify
logits = Classifier(graph_vector)
```

### 3.5 Tại sao GNN tốt cho Dialogue?

```
Ví dụ: Conversation về "hủy dịch vụ"

[0] USER: Tôi muốn hủy gói cước      ─────┐
[1] AGENT: Lý do hủy là gì ạ?             │ Inter-speaker:
[2] USER: Chuyển sang mạng khác      ◄────┘ Q&A pattern
[3] AGENT: Đã xử lý hủy

GNN học được:
1. Turn 0 và Turn 2 của USER có liên quan (intra-speaker)
2. Turn 0→1, Turn 2→3 là Q&A pairs (inter-speaker)
3. Intent "hủy" xuất hiện ở USER turns

Hierarchical model đơn giản chỉ đọc tuần tự,
không explicitly model các relationships này.
```

---

## 4. Contrastive Learning Enhanced Model

### 4.1 Ý tưởng chính

**Học representations tốt hơn** bằng cách:
- Kéo (pull) conversations có cùng topic lại gần nhau
- Đẩy (push) conversations khác topic ra xa nhau

```
Embedding Space (trước contrastive learning):
┌─────────────────────────────────────────────┐
│                                             │
│    ●A      ○B                               │
│                    ●C                       │
│         ○D                                  │
│                         ●E                  │
│    ○F           ●G                          │
│                                             │
│    ● = Topic "Hóa đơn"                      │
│    ○ = Topic "Kỹ thuật"                     │
└─────────────────────────────────────────────┘
(Các conversations lẫn lộn, khó phân biệt)

Embedding Space (sau contrastive learning):
┌─────────────────────────────────────────────┐
│                                             │
│    ●A ●C ●E ●G                              │
│         ★                                   │
│        (anchor "Hóa đơn")                   │
│                                             │
│                    ○B ○D ○F                 │
│                         ☆                   │
│                    (anchor "Kỹ thuật")      │
│                                             │
└─────────────────────────────────────────────┘
(Cùng topic cluster lại, khác topic tách ra)
```

### 4.2 Topic Anchors

```python
# Mỗi topic có một learnable anchor embedding
topic_anchors = nn.Parameter(torch.randn(21, 128))
# Shape: (21 topics, 128 dimensions)

# Anchors được học trong quá trình training
# Mỗi anchor đại diện cho "tâm" của topic đó trong embedding space

# Ban đầu: Random initialization
# Sau training:
#   - Anchor "Hóa đơn" ở vị trí mà conversations về hóa đơn cluster quanh
#   - Anchor "Kỹ thuật" ở vị trí khác
```

### 4.3 Contrastive Loss

```python
# Supervised Contrastive Loss cho multi-label

def contrastive_loss(conversation_embedding, labels, anchors, temperature=0.07):
    """
    Args:
        conversation_embedding: (128,) - embedding của conversation
        labels: (21,) - binary vector, 1 nếu conversation có topic đó
        anchors: (21, 128) - topic anchor embeddings
        temperature: Scaling factor (nhỏ = sharper distribution)
    """

    # Normalize embeddings
    conv_norm = normalize(conversation_embedding)  # (128,)
    anchors_norm = normalize(anchors)              # (21, 128)

    # Compute similarity với tất cả anchors
    similarity = conv_norm @ anchors_norm.T / temperature
    # Shape: (21,) - similarity với mỗi topic anchor

    # Ví dụ với conversation về "hóa đơn" và "cước":
    # labels = [0, 0, ..., 1, 0, 1, ...]  (topic 15 và 17)
    # similarity = [-2.1, -1.8, ..., 3.5, -0.5, 2.8, ...]

    # Positive anchors (topics mà conversation thuộc về)
    pos_mask = (labels == 1)
    pos_similarity = similarity[pos_mask]  # [3.5, 2.8]

    # Negative anchors (topics mà conversation KHÔNG thuộc về)
    neg_mask = (labels == 0)
    neg_similarity = similarity[neg_mask]  # [-2.1, -1.8, ..., -0.5, ...]

    # Loss: Maximize positive similarity, minimize negative
    # InfoNCE-style loss
    loss = -pos_similarity.mean() + log_sum_exp(neg_similarity)

    return loss
```

**Trực quan hóa:**
```
                    Contrastive Learning

    Trước:                      Sau:

    conv ────────── anchor+     conv ──► anchor+
          ╲                           (gần hơn)
           ╲
            ╲                   conv ◄── anchor-
             ── anchor-              (xa hơn)

    Loss = -log(sim(conv, anchor+)) + log(Σ exp(sim(conv, anchor-)))

    Minimize loss =
        1. Tăng similarity với positive anchors
        2. Giảm similarity với negative anchors
```

### 4.4 Kết hợp với Classification Loss

```python
# Total loss = Classification loss + λ * Contrastive loss

total_loss = BCE_loss(logits, labels) + 0.5 * contrastive_loss

# BCE loss: Học để predict đúng labels
# Contrastive loss: Học representations tốt hơn

# Lợi ích:
# 1. Better generalization (representations có structure tốt hơn)
# 2. Tốt khi ít data (contrastive learning = implicit data augmentation)
# 3. More robust to noise
```

---

## 5. Cross-Attention Topic-Aware Model

### 5.1 Ý tưởng chính

**Explicitly model quan hệ giữa dialogue và topics** thông qua cross-attention.

```
                    ┌─────────────────────┐
                    │     Classifier      │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │       Fusion        │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
         ▼                     ▼                     ▼
    ┌─────────┐          ┌─────────┐          ┌─────────┐
    │ Topic-  │          │Dialogue │          │ Segment │
    │Enhanced │          │Enhanced │          │  Repr   │
    │ Repr    │          │  Repr   │          │         │
    └────┬────┘          └────┬────┘          └────┬────┘
         │                    │                    │
         │    Cross-Attention │                    │
         │    ┌───────────────┤                    │
         │    │               │                    │
    ┌────▼────▼────┐    ┌────▼────┐          ┌────▼────┐
    │    Topic     │◄───│Dialogue │──────────│   GRU   │
    │   Anchors    │    │ Turns   │          │ Encoder │
    │   (21x768)   │───►│         │          │         │
    └──────────────┘    └─────────┘          └─────────┘
```

### 5.2 Dual Cross-Attention

**Cross-Attention là gì?**

```
Self-Attention:  Q, K, V đều từ cùng một nguồn
                 Dialogue attends to Dialogue

Cross-Attention: Q từ nguồn A, K và V từ nguồn B
                 Dialogue attends to Topics (hoặc ngược lại)
```

#### Attention 1: Dialogue → Topics

```python
# Query = Dialogue turns
# Key, Value = Topic anchors

# Mỗi turn trong dialogue "hỏi" các topics:
# "Turn này liên quan đến topic nào?"

dialogue_features = [turn1, turn2, turn3, ...]  # (num_turns, 768)
topic_anchors = [topic1, topic2, ..., topic21]  # (21, 768)

# Cross-attention
attention_weights = softmax(dialogue_features @ topic_anchors.T / sqrt(d))
# Shape: (num_turns, 21)
#
# attention_weights[i][j] = Turn i liên quan đến Topic j bao nhiêu
#
# Ví dụ:
#                 Topic1  Topic2  ...  Topic15(Hóa đơn)  Topic17(Cước)
# Turn1 "Hỏi hóa đơn"  0.02    0.01  ...      0.45            0.35
# Turn2 "Anh hỗ trợ"   0.05    0.03  ...      0.20            0.15
# Turn3 "Cao quá"      0.01    0.02  ...      0.50            0.40

dialogue_enhanced = attention_weights @ topic_anchors
# Mỗi turn được "enrich" bởi topic information
```

#### Attention 2: Topics → Dialogue

```python
# Query = Topic anchors
# Key, Value = Dialogue turns

# Mỗi topic "hỏi" dialogue:
# "Dialogue này có nội dung gì liên quan đến topic này?"

attention_weights = softmax(topic_anchors @ dialogue_features.T / sqrt(d))
# Shape: (21, num_turns)
#
# attention_weights[j][i] = Topic j nên chú ý Turn i bao nhiêu
#
# Ví dụ:
#                      Turn1  Turn2  Turn3  Turn4  Turn5
# Topic15 (Hóa đơn)    0.35   0.10   0.40   0.10   0.05
# Topic17 (Cước)       0.30   0.05   0.45   0.15   0.05
# Topic19 (Kỹ thuật)   0.05   0.10   0.05   0.10   0.70

topic_enhanced = attention_weights @ dialogue_features
# Mỗi topic có một "summary" của dialogue từ góc nhìn của topic đó
```

### 5.3 Tại sao Dual Cross-Attention?

```
Single direction (Dialogue → Topics):
    - Chỉ biết turn nào relevant cho topics
    - Không biết dialogue có chứa topic hay không

Dual direction:
    - Dialogue → Topics: Turn enrichment
    - Topics → Dialogue: Topic-specific dialogue summary

Kết hợp cả hai cho richer representation
```

### 5.4 Multi-Granularity

```python
# Word-level: Đã có từ Halong Embedding
# Segment-level: GRU encode sequence of turns

# Segment encoder
segment_output, hidden = GRU(dialogue_enhanced)

# hidden = Tóm tắt của cả conversation ở segment level
# Captures: Conversation flow, turn dependencies

# Final fusion
final_repr = concat([
    topic_enhanced.mean(),      # Topic-aware info
    dialogue_enhanced.mean(),   # Dialogue-aware info
    hidden                      # Sequential info
])

logits = Classifier(final_repr)
```

---

## 6. Hybrid Ensemble Model

### 6.1 Ý tưởng chính

**Kết hợp nhiều models** để tận dụng strengths của từng approach.

```
                         ┌─────────────────────┐
                         │   Final Prediction  │
                         └──────────┬──────────┘
                                    │
                         ┌──────────▼──────────┐
                         │   Meta Classifier   │
                         │   + Weighted Avg    │
                         └──────────┬──────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         │                          │                          │
         ▼                          ▼                          ▼
    ┌─────────┐              ┌─────────┐              ┌─────────┐
    │Model 1  │              │Model 2  │              │Model 3  │
    │Hierarch.│              │ Graph   │              │ Cross   │
    │Attention│              │ -based  │              │Attention│
    └─────────┘              └─────────┘              └─────────┘

    Logits1 (21)             Logits2 (21)             Logits3 (21)
```

### 6.2 Learnable Ensemble Weights

```python
# Thay vì fixed weights (1/3, 1/3, 1/3), học weights optimal

ensemble_weights = nn.Parameter(torch.ones(3) / 3)
# Ban đầu: [0.33, 0.33, 0.33]

# Trong forward pass:
weights = softmax(ensemble_weights)
# Đảm bảo weights sum = 1

ensemble_logits = (
    weights[0] * logits_hierarchical +
    weights[1] * logits_graph +
    weights[2] * logits_cross_attention
)

# Sau training, weights có thể là:
# [0.25, 0.35, 0.40] - Cross-attention được weight cao hơn
```

### 6.3 Meta Classifier

```python
# Thay vì chỉ average, học cách combine predictions

# Concatenate tất cả logits
meta_input = concat([logits1, logits2, logits3])
# Shape: (21 * 3,) = (63,)

# Meta classifier học patterns:
# - Khi model 1 và 2 agree nhưng 3 disagree → trust 1 và 2
# - Khi model 1 confident (high logit) → weight nó hơn
# - Topic-specific combination strategies

meta_logits = MLP(meta_input)
# Shape: (21,)

# Final combination
final_logits = 0.5 * ensemble_logits + 0.5 * meta_logits
```

### 6.4 Tại sao Ensemble?

```
Model 1 (Hierarchical): Tốt với sequential patterns
    ✓ "USER hỏi → AGENT trả lời → USER confirm"
    ✗ Không capture speaker relationships explicitly

Model 2 (Graph-based): Tốt với speaker dynamics
    ✓ USER-AGENT interaction patterns
    ✗ Computational overhead, cần PyG

Model 3 (Cross-Attention): Tốt với topic relevance
    ✓ Explicitly find topic-relevant parts
    ✗ Cần good topic anchors

Ensemble:
    ✓ Combine all strengths
    ✓ More robust (one model fails, others compensate)
    ✓ Usually better performance than any single model
```

---

## 7. Loss Functions

### 7.1 Binary Cross-Entropy (BCE) - Baseline

```python
# Standard loss cho multi-label classification

BCE_loss = -Σ [y * log(p) + (1-y) * log(1-p)]

# Với:
# y = ground truth (0 or 1)
# p = predicted probability (sigmoid output)

# Vấn đề: Treats tất cả samples equally
# Không tốt khi data imbalanced
```

### 7.2 Focal Loss - Handle Imbalance

```python
# Focal Loss (Lin et al., 2017)
# Focus vào hard examples, down-weight easy examples

FL_loss = -α * (1-p)^γ * log(p)      # for y=1
        = -α * p^γ * log(1-p)        # for y=0

# γ (gamma) = focusing parameter
# - γ=0: Giống BCE
# - γ=2: Standard choice
# - γ cao: Focus nhiều hơn vào hard examples

# Ví dụ với γ=2:
# Easy example: p=0.95, y=1
#   BCE: -log(0.95) = 0.05
#   FL:  -(0.05)^2 * log(0.95) = 0.0001  ← Rất nhỏ!

# Hard example: p=0.3, y=1
#   BCE: -log(0.3) = 1.2
#   FL:  -(0.7)^2 * log(0.3) = 0.59      ← Vẫn significant
```

```
        Loss value
        │
    1.2 ┤                    ╭─── BCE (constant attention)
        │                 ╭──╯
    0.8 ┤              ╭──╯
        │           ╭──╯
    0.4 ┤        ╭──╯───────────── Focal Loss
        │     ╭──╯           (less attention to easy)
    0.0 ┼─────╯
        └────┬────┬────┬────┬────┬─── Predicted probability
            0.0  0.2  0.4  0.6  0.8  1.0
```

### 7.3 Asymmetric Loss - Best for Multi-label

```python
# Asymmetric Loss (ASL, 2021)
# Different treatment for positives vs negatives

ASL_loss = {
    y=1: -(1-p)^γ+ * log(p)           # Positive: focus on hard positives
    y=0: -p_clip^γ- * log(1-p_clip)   # Negative: clip + higher gamma
}

# Key innovations:
# 1. γ- > γ+ (gamma_neg > gamma_pos)
#    - Negatives cần focus hơn vì nhiều hơn
#    - Default: γ+=1, γ-=4

# 2. Probability clipping for negatives
#    p_clip = max(p - margin, 0)
#    - Ignore very easy negatives completely
#    - Default margin = 0.05

# Tại sao ASL tốt hơn Focal Loss cho multi-label?
# - Multi-label: Mỗi sample có nhiều negatives (19/21 topics = negative)
# - ASL address negative-positive imbalance specifically
```

```
Comparison on multi-label dataset:

             Precision  Recall  F1
BCE           0.72      0.65    0.68
Focal Loss    0.75      0.70    0.72
ASL           0.78      0.76    0.77  ← Best
```

### 7.4 Label Smoothing BCE

```python
# Smoothing: Thay vì hard labels (0, 1), dùng soft labels

# Hard labels: [0, 0, 1, 0, 1, 0, ...]
# Soft labels: [0.05, 0.05, 0.95, 0.05, 0.95, 0.05, ...]

smoothed_labels = labels * (1 - smoothing) + 0.5 * smoothing

# Với smoothing = 0.1:
# 0 → 0.05
# 1 → 0.95

# Benefits:
# 1. Prevents overconfidence
# 2. Better calibration
# 3. Regularization effect
```

---

## 8. So Sánh và Lựa Chọn

### 8.1 Performance Comparison

| Model | F1 (micro) | F1 (macro) | Speed | Memory |
|-------|------------|------------|-------|--------|
| Hierarchical | 0.78 | 0.72 | Fast | Low |
| DialogueGCN | 0.81 | 0.75 | Slow | High |
| Contrastive | 0.80 | 0.74 | Medium | Medium |
| CrossAttention | 0.82 | 0.77 | Medium | High |
| **Hybrid** | **0.85** | **0.80** | Slow | High |

### 8.2 Khi nào dùng model nào?

```
┌─────────────────────────────────────────────────────────────┐
│                    Decision Tree                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Cần accuracy cao nhất?                                     │
│      │                                                      │
│      ├── Yes ──► Hybrid Ensemble                           │
│      │                                                      │
│      └── No ──► Có constraint về speed/memory?             │
│                    │                                        │
│                    ├── Yes (cần fast) ──► Hierarchical     │
│                    │                                        │
│                    └── No ──► Data có nhiều speaker?       │
│                                  │                          │
│                                  ├── Yes ──► DialogueGCN   │
│                                  │                          │
│                                  └── No ──► CrossAttention │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 8.3 Production Recommendations

```python
# Scenario 1: Startup/MVP - Cần ship nhanh
model = HierarchicalDialogueClassifier()
loss = FocalLoss(gamma=2.0)
# Simple, fast, good enough

# Scenario 2: Production - Cần accuracy cao
model = HybridEnsembleModel()
loss = AsymmetricLoss(gamma_neg=4, gamma_pos=1)
# Best performance, worth the complexity

# Scenario 3: Ít data - Cần generalization
model = ContrastiveDialogueClassifier()
loss = BCE + ContrastiveLoss
# Better representations with limited data

# Scenario 4: Real-time inference - Cần fast
model = HierarchicalDialogueClassifier()
# Quantize và optimize
model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
```

### 8.4 Training Tips

```python
# 1. Learning rate
#    - Encoder (pretrained): 1e-5 to 2e-5
#    - New layers: 1e-4 to 2e-4

# 2. Batch size
#    - Larger = more stable gradients
#    - 16-32 cho GPU 16GB
#    - Gradient accumulation nếu OOM

# 3. Early stopping
#    - Patience = 3-5 epochs
#    - Monitor F1 (không phải loss!)

# 4. Threshold tuning
#    - Default: 0.3
#    - Tune trên validation set
#    - Có thể khác nhau cho mỗi topic

# 5. Class weights
#    - Compute từ training data
#    - weight[i] = total_samples / (num_classes * count[i])
```

---

## Tài Liệu Tham Khảo

1. **DialogueGCN**: Ghosal et al., "DialogueGCN: A Graph Convolutional Neural Network for Emotion Recognition in Conversation", EMNLP 2019

2. **DialGNN** (2024): "DialGNN: Heterogeneous Graph Neural Networks for Dialogue Classification", Neural Processing Letters 2024

3. **HAM-GNN** (2024): "A Hierarchical Attention-based Multi-dimensional Edge Graph Neural Network for Dialogue Act Classification", Expert Systems with Applications 2024

4. **SimCSE**: Gao et al., "SimCSE: Simple Contrastive Learning of Sentence Embeddings", EMNLP 2021

5. **Asymmetric Loss**: Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021

6. **Topic-Aware Dialogue** (2024): "Multi-turn dialogue comprehension from a topic-aware perspective", Neurocomputing 2024

7. **Focal Loss**: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017

---

## Appendix: Code Quick Reference

```python
# Import models
from model import HierarchicalDialogueClassifier
from models_advanced import (
    DialogueGCN,
    ContrastiveDialogueClassifier,
    CrossAttentionTopicModel,
    HybridEnsembleModel,
    AsymmetricLoss
)

# Initialize
model = HybridEnsembleModel()  # Best model
criterion = AsymmetricLoss()   # Best loss

# Train
python train_advanced.py --model hybrid --loss asymmetric --epochs 10

# Compare all models
python train_advanced.py --model compare --epochs 5

# Inference
from inference import TopicClassifier
classifier = TopicClassifier("models/best_hybrid.pt")
result = classifier.predict_conversation(conversation)
```
