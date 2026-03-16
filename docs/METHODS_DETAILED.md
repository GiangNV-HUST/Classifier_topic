# PHƯƠNG PHÁP MULTI-LABEL DIALOGUE CLASSIFICATION CHI TIẾT

> Tài liệu mô tả chi tiết các phương pháp phân loại đa nhãn cho hội thoại VNPT
> Cập nhật: 02/02/2026

---

## MỤC LỤC

1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Xử lý dữ liệu](#2-xử-lý-dữ-liệu)
3. [Phương pháp 1: PhoBERT Baseline](#3-phương-pháp-1-phobert-baseline)
4. [Phương pháp 2: Hierarchical Dialogue Classifier](#4-phương-pháp-2-hierarchical-dialogue-classifier)
5. [Phương pháp 3: CrossAttention Topic-Aware](#5-phương-pháp-3-crossattention-topic-aware)
6. [Phương pháp 4: QLoRA Fine-tuned LLM](#6-phương-pháp-4-qlora-fine-tuned-llm)
7. [Phương pháp 5: Hybrid Ensemble](#7-phương-pháp-5-hybrid-ensemble)
8. [Phương pháp 6: DialogueGCN](#8-phương-pháp-6-dialogue-gcn)
9. [Phương pháp 7: RAG-based Classification](#9-phương-pháp-7-rag-based-classification)
10. [Phương pháp 8: Contrastive Learning](#10-phương-pháp-8-contrastive-learning)
11. [Phương pháp 9: Mamba State Space Model](#11-phương-pháp-9-mamba-state-space-model)
12. [Phương pháp 10: Mixture of Experts](#12-phương-pháp-10-mixture-of-experts)
    - [12.7 Các phương pháp mới phù hợp hơn (2024-2025)](#127-các-phương-pháp-mới-phù-hợp-hơn-2024-2025)
      - PP 11: SetFit (Few-shot Sentence Transformer)
      - PP 12: LAHA (Label Attention + Historical Attention)
      - PP 13: ViDeBERTa + Focal Loss
      - PP 14: CFPL (Coarse-to-Fine Prototype Learning)
      - PP 15: LLM-as-Judge Multi-Criteria Decomposition
    - [12.6 Phân tích nhược điểm lớn nhất](#126-phân-tích-nhược-điểm-lớn-nhất-của-các-phương-pháp)
13. [Tổng kết so sánh và lựa chọn](#13-tổng-kết-so-sánh-và-lựa-chọn)

---

## 1. TỔNG QUAN BÀI TOÁN

### 1.1 Định nghĩa bài toán

```
INPUT:  Đoạn hội thoại giữa Khách hàng - Bot - Tư vấn viên
OUTPUT: Danh sách các topic labels có trong hội thoại (1 hoặc nhiều)
```

### 1.2 Ví dụ cụ thể

**Input:**
```
[1]Khách_hàng: Internet nhà em chậm quá, sóng 4G cũng yếu luôn, modem nóng chắc hỏng rồi
[2]Bot: Vâng ạ, cho Bot xin phép hỏi thông tin để hỗ trợ quý khách
[3]Khách_hàng: Mạng chậm mà cước tháng này vẫn 300k, sao kỳ vậy?
[4]Tư_vấn_viên: Dạ chào anh/chị, cho em xin số thuê bao cần kiểm tra ạ
```

**Output:**
```
Labels: [14, 15, 16, 19]
- 14: CLDV (Chất lượng dịch vụ) - "Internet chậm"
- 15: CLM (Chất lượng mạng) - "sóng 4G yếu"
- 16: Cước - "cước 300k"
- 19: Báo hỏng - "modem hỏng"
```

### 1.3 Đặc điểm bài toán

| Đặc điểm | Giá trị | Thách thức |
|----------|---------|------------|
| Số lượng labels | 21 classes | Multi-label classification |
| Labels/sample | 1-5 labels | Variable output size |
| Ngôn ngữ | Tiếng Việt | Cần model Vietnamese |
| Văn phong | Informal, viết tắt, lỗi chính tả | Robust encoding |
| Cấu trúc | Multi-turn dialogue | Context dependency |
| Dữ liệu | ~200 samples | Small data problem |

### 1.4 Danh sách 21 Topics

```python
TOPIC_LIST = [
    "Tư vấn",           # 1  - Hỏi thông tin chung
    "Đăng ký",          # 2  - Muốn đăng ký dịch vụ mới
    "Gia hạn",          # 3  - Gia hạn dịch vụ hiện tại
    "Bổ sung",          # 4  - Thêm dịch vụ/gói cước
    "Thay đổi",         # 5  - Đổi gói/địa chỉ/thông tin
    "Di chuyển",        # 6  - Chuyển địa điểm dịch vụ
    "Tạm dừng",         # 7  - Tạm ngưng dịch vụ
    "Khôi phục",        # 8  - Mở lại dịch vụ đã tạm dừng
    "Thanh lý",         # 9  - Kết thúc hợp đồng
    "Chuyển đổi",       # 10 - Chuyển đổi loại hình dịch vụ
    "Chuyển nhượng",    # 11 - Chuyển chủ hợp đồng
    "Hủy",              # 12 - Hủy dịch vụ
    "Khác",             # 13 - Vấn đề khác
    "CLDV",             # 14 - Chất lượng dịch vụ (Internet chậm)
    "CLM",              # 15 - Chất lượng mạng (sóng 4G/5G)
    "Cước",             # 16 - Thắc mắc về cước phí
    "Hóa đơn",          # 17 - Vấn đề hóa đơn/thanh toán
    "CLPV",             # 18 - Chất lượng phục vụ
    "Báo hỏng",         # 19 - Thiết bị hỏng (modem, đầu thu)
    "Khuyến mại",       # 20 - Hỏi về khuyến mại
    "Nâng cấp"          # 21 - Nâng cấp gói/thiết bị
]
```

---

## 2. XỬ LÝ DỮ LIỆU

### 2.1 Cấu trúc dữ liệu thô

```json
{
    "id": "conv_001",
    "conversation": "[1]Khách_hàng: Internet chậm quá...\n[2]Bot: Vâng ạ...",
    "labels_1based": [14, 16],
    "label_names": ["CLDV", "Cước"],
    "multi_hot": [0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0],
    "num_labels": 2
}
```

### 2.2 Pipeline xử lý dữ liệu

```
┌─────────────────────────────────────────────────────────────────┐
│                      RAW CONVERSATION                            │
│  "[1]Khách_hàng: mạng chậm quá\n[2]Bot: Vâng ạ..."              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STEP 1: PARSE UTTERANCES                      │
│  Tách từng lượt nói với metadata                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  utterances = [                                                  │
│    {"turn": 1, "speaker": "Khách_hàng", "text": "mạng chậm..."},│
│    {"turn": 2, "speaker": "Bot", "text": "Vâng ạ..."},          │
│    {"turn": 3, "speaker": "Khách_hàng", "text": "cước cao..."},  │
│    {"turn": 4, "speaker": "Tư_vấn_viên", "text": "Dạ chào..."}  │
│  ]                                                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STEP 2: TEXT PREPROCESSING                    │
│  - Chuẩn hóa Unicode (NFC)                                       │
│  - Lowercase (optional)                                          │
│  - Giữ nguyên viết tắt, lỗi chính tả (để model học)             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STEP 3: TOKENIZATION                          │
│                                                                  │
│  Phương pháp A: Concatenate all (cho PhoBERT)                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ [CLS] Khách_hàng: mạng chậm [SEP] Bot: Vâng ạ [SEP] ... │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  Phương pháp B: Separate utterances (cho Hierarchical)          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ Utterance 1: [CLS] mạng chậm quá [SEP] → embedding_1     │   │
│  │ Utterance 2: [CLS] Vâng ạ [SEP] → embedding_2            │   │
│  │ Utterance 3: [CLS] cước cao quá [SEP] → embedding_3      │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STEP 4: LABEL ENCODING                        │
│                                                                  │
│  Multi-hot encoding (21 dimensions):                             │
│  Labels [14, 16] → [0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0] │
│                                              ↑   ↑               │
│                                           CLDV  Cước             │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 Code xử lý dữ liệu

```python
import re
import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

class DialogueDataset(Dataset):
    def __init__(self, data_path, tokenizer_name="vinai/phobert-base", max_length=256):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.num_labels = 21

        # Load data
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def parse_conversation(self, conversation: str) -> list:
        """
        Parse conversation thành list các utterances

        Input:  "[1]Khách_hàng: mạng chậm\n[2]Bot: Vâng ạ"
        Output: [
            {"turn": 1, "speaker": "Khách_hàng", "text": "mạng chậm"},
            {"turn": 2, "speaker": "Bot", "text": "Vâng ạ"}
        ]
        """
        utterances = []
        pattern = r'\[(\d+)\](\w+): (.+?)(?=\[\d+\]|$)'

        for match in re.finditer(pattern, conversation, re.DOTALL):
            turn = int(match.group(1))
            speaker = match.group(2)
            text = match.group(3).strip()
            utterances.append({
                "turn": turn,
                "speaker": speaker,
                "text": text
            })

        return utterances

    def prepare_input_concat(self, conversation: str) -> str:
        """
        Phương pháp A: Nối tất cả utterances với speaker prefix
        Phù hợp cho PhoBERT baseline
        """
        utterances = self.parse_conversation(conversation)

        # Format: "Khách_hàng: text1 [SEP] Bot: text2 [SEP] ..."
        texts = []
        for utt in utterances:
            texts.append(f"{utt['speaker']}: {utt['text']}")

        return " [SEP] ".join(texts)

    def prepare_input_hierarchical(self, conversation: str) -> list:
        """
        Phương pháp B: Tách riêng từng utterance
        Phù hợp cho Hierarchical models
        """
        utterances = self.parse_conversation(conversation)
        return [utt['text'] for utt in utterances]

    def __getitem__(self, idx):
        item = self.data[idx]

        # Prepare input text
        input_text = self.prepare_input_concat(item['conversation'])

        # Tokenize
        encoding = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Labels (multi-hot)
        labels = torch.tensor(item['multi_hot'], dtype=torch.float)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': labels
        }
```

### 2.4 Data Augmentation cho Small Data

Với chỉ 200 samples, cần augmentation:

```python
class DataAugmentation:
    """
    Các kỹ thuật augmentation cho dialogue
    """

    def __init__(self):
        # Từ điển thay thế đồng nghĩa
        self.synonyms = {
            "chậm": ["lag", "giật", "đơ", "ì ạch", "rùa bò"],
            "hỏng": ["hư", "chết", "die", "không hoạt động", "tịt"],
            "cao": ["đắt", "mắc", "khủng", "chát"],
            "yếu": ["kém", "tệ", "dở", "không ổn"],
        }

        # Lỗi chính tả phổ biến
        self.typos = {
            "internet": ["intenet", "intermet", "mạng", "net"],
            "modem": ["módem", "modem", "cục phát wifi"],
            "cước": ["cuóc", "cuoc", "phí"],
        }

    def synonym_replacement(self, text: str, p=0.3) -> str:
        """Thay thế từ bằng từ đồng nghĩa"""
        words = text.split()
        new_words = []

        for word in words:
            word_lower = word.lower()
            if word_lower in self.synonyms and random.random() < p:
                new_words.append(random.choice(self.synonyms[word_lower]))
            else:
                new_words.append(word)

        return ' '.join(new_words)

    def add_typos(self, text: str, p=0.2) -> str:
        """Thêm lỗi chính tả để model robust hơn"""
        for correct, typos in self.typos.items():
            if correct in text.lower() and random.random() < p:
                text = text.replace(correct, random.choice(typos))
        return text

    def utterance_dropout(self, utterances: list, p=0.1) -> list:
        """Bỏ ngẫu nhiên 1 utterance (không bỏ của khách hàng)"""
        if len(utterances) <= 2:
            return utterances

        result = []
        for utt in utterances:
            if utt['speaker'] == 'Khách_hàng' or random.random() > p:
                result.append(utt)

        return result

    def augment(self, conversation: str, labels: list) -> tuple:
        """Pipeline augmentation đầy đủ"""
        # Parse
        utterances = self.parse_conversation(conversation)

        # Augment từng utterance của khách hàng
        for utt in utterances:
            if utt['speaker'] == 'Khách_hàng':
                utt['text'] = self.synonym_replacement(utt['text'])
                utt['text'] = self.add_typos(utt['text'])

        # Utterance dropout
        utterances = self.utterance_dropout(utterances)

        # Reconstruct conversation
        new_conv = self.rebuild_conversation(utterances)

        return new_conv, labels  # Labels giữ nguyên
```

### 2.5 Train/Val/Test Split

```python
from sklearn.model_selection import train_test_split
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

def split_multilabel_data(data, test_size=0.2, val_size=0.1):
    """
    Split data với stratification cho multi-label
    Đảm bảo phân bố labels đồng đều giữa các tập
    """
    # Lấy multi-hot labels
    X = list(range(len(data)))
    y = np.array([item['multi_hot'] for item in data])

    # Split train+val / test
    mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, test_idx in mskf.split(X, y):
        # Chỉ lấy fold đầu tiên
        X_train_val = [data[i] for i in train_idx]
        X_test = [data[i] for i in test_idx]
        break

    # Split train / val từ train_val
    y_train_val = np.array([item['multi_hot'] for item in X_train_val])

    for train_idx, val_idx in mskf.split(range(len(X_train_val)), y_train_val):
        X_train = [X_train_val[i] for i in train_idx]
        X_val = [X_train_val[i] for i in val_idx]
        break

    return X_train, X_val, X_test

# Kết quả với 200 samples:
# Train: 160 samples (80%)
# Val:   20 samples (10%)
# Test:  20 samples (10%)
```

---

## 3. PHƯƠNG PHÁP 1: PhoBERT BASELINE

### 3.1 Tổng quan

PhoBERT là pre-trained BERT cho tiếng Việt, được train trên 20GB văn bản tiếng Việt.

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT                                    │
│  "Khách_hàng: mạng chậm [SEP] Bot: Vâng ạ [SEP] Khách: cước cao"│
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      TOKENIZER                                   │
│  PhoBERT Tokenizer (BPE, vocab_size=64000)                      │
│  Output: input_ids [101, 2054, 3012, ...], attention_mask       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PhoBERT ENCODER                             │
│  12 Transformer layers, hidden_size=768                          │
│  Output: [batch, seq_len, 768]                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      POOLING ([CLS] token)                       │
│  Lấy hidden state của token [CLS]                               │
│  Output: [batch, 768]                                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      CLASSIFIER HEAD                             │
│  Linear(768 → 21) + Sigmoid                                      │
│  Output: [batch, 21] probabilities                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      THRESHOLD                                   │
│  prob > 0.5 → label = 1                                          │
│  Output: Multi-hot predictions                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Code Implementation

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class PhoBERTClassifier(nn.Module):
    """
    PhoBERT baseline cho multi-label classification
    """

    def __init__(self, num_labels=21, dropout=0.1):
        super().__init__()

        # Load PhoBERT
        self.phobert = AutoModel.from_pretrained("vinai/phobert-base")
        self.hidden_size = self.phobert.config.hidden_size  # 768

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)

        # Không dùng softmax vì multi-label
        # Dùng sigmoid để mỗi label độc lập
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        """
        Forward pass

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]

        Returns:
            logits: [batch, num_labels] raw scores
            probs: [batch, num_labels] probabilities 0-1
        """
        # PhoBERT encoding
        outputs = self.phobert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Lấy [CLS] token embedding
        # outputs.last_hidden_state: [batch, seq_len, 768]
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, 768]

        # Classification
        x = self.dropout(cls_embedding)
        logits = self.classifier(x)  # [batch, 21]
        probs = self.sigmoid(logits)  # [batch, 21]

        return logits, probs

    def predict(self, input_ids, attention_mask, threshold=0.5):
        """
        Predict với threshold

        Returns:
            predictions: [batch, num_labels] binary 0/1
        """
        _, probs = self.forward(input_ids, attention_mask)
        predictions = (probs > threshold).float()
        return predictions
```

### 3.3 Loss Function cho Multi-Label

```python
class MultiLabelLoss(nn.Module):
    """
    Binary Cross Entropy Loss cho multi-label
    Mỗi label được xem như một bài toán binary classification độc lập
    """

    def __init__(self, pos_weight=None):
        super().__init__()
        # pos_weight để xử lý class imbalance
        # Nếu label hiếm, tăng weight để model chú ý hơn
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        """
        Args:
            logits: [batch, num_labels] raw scores (chưa sigmoid)
            targets: [batch, num_labels] multi-hot labels

        Returns:
            loss: scalar
        """
        return self.loss_fn(logits, targets)


class FocalLoss(nn.Module):
    """
    Focal Loss - giảm weight cho easy examples, tập trung vào hard examples
    Đặc biệt tốt khi có class imbalance

    FL(p) = -α(1-p)^γ * log(p)  nếu y=1
          = -(1-α)p^γ * log(1-p) nếu y=0
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        # Tính focal weight
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma

        # Tính alpha weight
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        # BCE loss
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )

        # Focal loss
        loss = alpha_weight * focal_weight * bce
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss - xử lý tốt positive/negative imbalance
    Giảm contribution của easy negatives

    Tốt cho multi-label với nhiều negative labels
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        # Asymmetric clipping cho negatives
        probs_neg = (probs * (1 - targets)).clamp(min=self.clip)
        probs_pos = probs * targets

        # Asymmetric focusing
        loss_pos = targets * torch.log(probs_pos.clamp(min=1e-8)) * \
                   ((1 - probs_pos) ** self.gamma_pos)
        loss_neg = (1 - targets) * torch.log((1 - probs_neg).clamp(min=1e-8)) * \
                   (probs_neg ** self.gamma_neg)

        loss = -loss_pos - loss_neg
        return loss.mean()
```

### 3.4 Training Loop

```python
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score

def train_phobert(model, train_loader, val_loader, epochs=10, lr=2e-5):
    """
    Training loop cho PhoBERT classifier
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Optimizer với weight decay
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # Learning rate scheduler
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # Loss function
    criterion = FocalLoss(alpha=0.25, gamma=2.0)

    best_f1 = 0

    for epoch in range(epochs):
        # ========== TRAINING ==========
        model.train()
        train_loss = 0

        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # Forward
            optimizer.zero_grad()
            logits, _ = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

        # ========== VALIDATION ==========
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels']

                preds = model.predict(input_ids, attention_mask, threshold=0.5)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        # Calculate metrics
        f1_micro = f1_score(all_labels, all_preds, average='micro')
        f1_macro = f1_score(all_labels, all_preds, average='macro')

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f}")
        print(f"  Val F1 Micro: {f1_micro:.4f}, F1 Macro: {f1_macro:.4f}")

        # Save best model
        if f1_micro > best_f1:
            best_f1 = f1_micro
            torch.save(model.state_dict(), 'best_phobert.pt')

    return model
```

### 3.5 Threshold Optimization

```python
def optimize_threshold(model, val_loader, device):
    """
    Tìm threshold tối ưu cho mỗi label

    Thay vì dùng 0.5 cho tất cả, tìm threshold riêng cho từng class
    để maximize F1-score
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']

            _, probs = model(input_ids, attention_mask)

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Tìm threshold tối ưu cho mỗi label
    optimal_thresholds = []

    for i in range(21):  # 21 labels
        best_thresh = 0.5
        best_f1 = 0

        for thresh in np.arange(0.1, 0.9, 0.05):
            preds = (all_probs[:, i] > thresh).astype(int)
            f1 = f1_score(all_labels[:, i], preds)

            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

        optimal_thresholds.append(best_thresh)
        print(f"Label {i+1}: threshold={best_thresh:.2f}, F1={best_f1:.3f}")

    return optimal_thresholds
```

### 3.6 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Đơn giản, dễ implement | ❌ Không capture dialogue structure |
| ✅ Pre-trained cho tiếng Việt | ❌ Max 256 tokens (có thể cắt conversation) |
| ✅ Training nhanh (~30 phút) | ❌ Không có speaker modeling |
| ✅ Inference nhanh (<100ms) | ❌ F1 chỉ ~0.75-0.80 |

---

## 4. PHƯƠNG PHÁP 2: HIERARCHICAL DIALOGUE CLASSIFIER

### 4.1 Tổng quan

Mô hình hierarchical encode từng utterance riêng, sau đó aggregate toàn bộ conversation.

```
┌─────────────────────────────────────────────────────────────────┐
│                      INPUT CONVERSATION                          │
└─────────────────────────────────────────────────────────────────┘
         │              │              │              │
         ▼              ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ Utterance 1  │ │ Utterance 2  │ │ Utterance 3  │ │ Utterance 4  │
│ "mạng chậm"  │ │ "Vâng ạ"     │ │ "cước cao"   │ │ "Dạ chào"    │
└──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘
         │              │              │              │
         ▼              ▼              ▼              ▼
┌──────────────────────────────────────────────────────────────────┐
│              UTTERANCE ENCODER (Shared PhoBERT)                  │
│              Encode mỗi utterance → embedding 768d               │
└──────────────────────────────────────────────────────────────────┘
         │              │              │              │
         ▼              ▼              ▼              ▼
    [e1: 768]      [e2: 768]      [e3: 768]      [e4: 768]
         │              │              │              │
         └──────────────┴──────────────┴──────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              CONVERSATION ENCODER (BiGRU/Transformer)            │
│              Capture dependencies giữa các utterances            │
│              Output: [batch, num_utterances, hidden]             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              ATTENTION POOLING                                   │
│              Weighted sum của utterance representations          │
│              Output: [batch, hidden]                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              CLASSIFIER                                          │
│              Linear → Sigmoid → 21 probabilities                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 Code Implementation

```python
import torch
import torch.nn as nn
from transformers import AutoModel

class HierarchicalDialogueClassifier(nn.Module):
    """
    Hierarchical model: Utterance Encoder → Conversation Encoder → Classifier
    """

    def __init__(self, num_labels=21, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()

        # ===== UTTERANCE ENCODER =====
        # Dùng PhoBERT để encode mỗi utterance
        self.utterance_encoder = AutoModel.from_pretrained("vinai/phobert-base")
        self.bert_hidden = self.utterance_encoder.config.hidden_size  # 768

        # Freeze BERT layers để training nhanh hơn (optional)
        # for param in self.utterance_encoder.parameters():
        #     param.requires_grad = False

        # Project xuống hidden_size nhỏ hơn
        self.utterance_proj = nn.Linear(self.bert_hidden, hidden_size)

        # ===== CONVERSATION ENCODER =====
        # BiGRU để capture sequential dependencies
        self.conversation_encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # ===== ATTENTION =====
        # Self-attention để aggregate utterance representations
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

        # ===== CLASSIFIER =====
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels)
        )

        self.sigmoid = nn.Sigmoid()

    def encode_utterances(self, utterances_batch):
        """
        Encode batch of utterances

        Args:
            utterances_batch: list of list of dicts
                [
                    [{"input_ids": ..., "attention_mask": ...}, ...],  # conv 1
                    [{"input_ids": ..., "attention_mask": ...}, ...],  # conv 2
                ]

        Returns:
            utterance_embeddings: [batch, max_utterances, hidden_size]
            utterance_mask: [batch, max_utterances]
        """
        batch_size = len(utterances_batch)
        max_utterances = max(len(conv) for conv in utterances_batch)

        # Flatten all utterances
        all_input_ids = []
        all_attention_masks = []
        utterance_counts = []

        for conv in utterances_batch:
            utterance_counts.append(len(conv))
            for utt in conv:
                all_input_ids.append(utt['input_ids'])
                all_attention_masks.append(utt['attention_mask'])

        # Stack and encode
        all_input_ids = torch.stack(all_input_ids)
        all_attention_masks = torch.stack(all_attention_masks)

        # PhoBERT encoding
        outputs = self.utterance_encoder(
            input_ids=all_input_ids,
            attention_mask=all_attention_masks
        )

        # [CLS] token embeddings
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [total_utterances, 768]
        cls_embeddings = self.utterance_proj(cls_embeddings)  # [total_utterances, hidden]

        # Reshape back to [batch, max_utterances, hidden]
        device = cls_embeddings.device
        hidden_size = cls_embeddings.size(-1)

        utterance_embeddings = torch.zeros(
            batch_size, max_utterances, hidden_size, device=device
        )
        utterance_mask = torch.zeros(batch_size, max_utterances, device=device)

        idx = 0
        for i, count in enumerate(utterance_counts):
            utterance_embeddings[i, :count] = cls_embeddings[idx:idx+count]
            utterance_mask[i, :count] = 1
            idx += count

        return utterance_embeddings, utterance_mask

    def forward(self, utterances_batch):
        """
        Forward pass

        Returns:
            logits: [batch, num_labels]
            probs: [batch, num_labels]
        """
        # 1. Encode utterances
        utterance_embs, mask = self.encode_utterances(utterances_batch)
        # utterance_embs: [batch, max_utt, hidden]

        # 2. Conversation encoding với BiGRU
        conv_outputs, _ = self.conversation_encoder(utterance_embs)
        # conv_outputs: [batch, max_utt, hidden*2]

        # 3. Attention pooling
        attn_scores = self.attention(conv_outputs).squeeze(-1)  # [batch, max_utt]
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [batch, max_utt]

        # Weighted sum
        conv_repr = torch.bmm(
            attn_weights.unsqueeze(1),  # [batch, 1, max_utt]
            conv_outputs                 # [batch, max_utt, hidden*2]
        ).squeeze(1)                     # [batch, hidden*2]

        # 4. Classification
        logits = self.classifier(conv_repr)
        probs = self.sigmoid(logits)

        return logits, probs
```

### 4.3 Speaker Embedding Enhancement

```python
class SpeakerAwareHierarchical(HierarchicalDialogueClassifier):
    """
    Thêm speaker embedding để model biết ai nói gì
    """

    def __init__(self, num_labels=21, hidden_size=256, num_speakers=3):
        super().__init__(num_labels, hidden_size)

        # Speaker embedding
        # 0: Khách_hàng, 1: Bot, 2: Tư_vấn_viên
        self.speaker_embedding = nn.Embedding(num_speakers, hidden_size)

        # Combine utterance + speaker
        self.combine = nn.Linear(hidden_size * 2, hidden_size)

    def encode_utterances_with_speaker(self, utterances_batch, speakers_batch):
        """
        Encode utterances với speaker information

        Args:
            speakers_batch: [batch, max_utterances] speaker ids
        """
        # Get base utterance embeddings
        utt_embs, mask = self.encode_utterances(utterances_batch)

        # Add speaker embeddings
        speaker_embs = self.speaker_embedding(speakers_batch)  # [batch, max_utt, hidden]

        # Concatenate and project
        combined = torch.cat([utt_embs, speaker_embs], dim=-1)  # [batch, max_utt, hidden*2]
        combined = self.combine(combined)  # [batch, max_utt, hidden]

        return combined, mask
```

### 4.4 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Capture dialogue structure | ❌ Phức tạp hơn baseline |
| ✅ Speaker-aware encoding | ❌ Training chậm hơn |
| ✅ Xử lý được conversation dài | ❌ Cần nhiều data hơn |
| ✅ F1 ~0.80-0.85 | ❌ Attention có thể overfit |

---

## 5. PHƯƠNG PHÁP 3: CROSSATTENTION TOPIC-AWARE

### 5.1 Tổng quan

Model học attention giữa conversation và từng topic description.

```
┌─────────────────────────────────────────────────────────────────┐
│                    CONVERSATION ENCODER                          │
│                    (PhoBERT/Hierarchical)                        │
│                    Output: conv_repr [batch, hidden]             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
         ▼                    ▼                    ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Topic 1    │    │   Topic 2    │    │   Topic 21   │
│  "Tư vấn"    │    │  "Đăng ký"   │    │  "Nâng cấp"  │
│              │    │              │    │              │
│  Embedding   │    │  Embedding   │    │  Embedding   │
│   [hidden]   │    │   [hidden]   │    │   [hidden]   │
└──────────────┘    └──────────────┘    └──────────────┘
         │                    │                    │
         └────────────────────┼────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CROSS ATTENTION                               │
│                                                                  │
│  Query: Topic embeddings [21, hidden]                           │
│  Key: Conversation repr [batch, hidden]                          │
│  Value: Conversation repr [batch, hidden]                        │
│                                                                  │
│  Output: Topic-aware scores [batch, 21]                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    SIGMOID → PREDICTIONS                         │
│                    [batch, 21] probabilities                     │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Code Implementation

```python
class CrossAttentionTopicModel(nn.Module):
    """
    Cross-attention giữa conversation và topic descriptions
    """

    def __init__(self, num_labels=21, hidden_size=768, num_heads=8):
        super().__init__()

        # Conversation encoder
        self.conv_encoder = AutoModel.from_pretrained("vinai/phobert-base")

        # Topic descriptions (learnable hoặc từ text)
        # Mỗi topic có một description embedding
        self.topic_descriptions = [
            "Khách hàng hỏi thông tin tư vấn về dịch vụ",
            "Khách hàng muốn đăng ký dịch vụ mới",
            "Khách hàng muốn gia hạn dịch vụ",
            # ... 21 descriptions
        ]

        # Encode topic descriptions
        self.topic_embeddings = nn.Parameter(
            torch.randn(num_labels, hidden_size)
        )

        # Cross attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )

        # Output projection
        self.output_proj = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def encode_topics_from_text(self, tokenizer):
        """
        Encode topic descriptions thành embeddings
        Chạy 1 lần khi khởi tạo
        """
        with torch.no_grad():
            topic_embs = []
            for desc in self.topic_descriptions:
                inputs = tokenizer(desc, return_tensors='pt', padding=True)
                outputs = self.conv_encoder(**inputs)
                cls_emb = outputs.last_hidden_state[:, 0, :]
                topic_embs.append(cls_emb)

            self.topic_embeddings.data = torch.cat(topic_embs, dim=0)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass với cross attention
        """
        batch_size = input_ids.size(0)

        # 1. Encode conversation
        conv_outputs = self.conv_encoder(input_ids, attention_mask)
        conv_hidden = conv_outputs.last_hidden_state  # [batch, seq, hidden]

        # 2. Expand topic embeddings cho batch
        topics = self.topic_embeddings.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [batch, 21, hidden]

        # 3. Cross attention
        # Query: topics, Key/Value: conversation
        attended, attn_weights = self.cross_attention(
            query=topics,
            key=conv_hidden,
            value=conv_hidden,
            key_padding_mask=(attention_mask == 0)
        )
        # attended: [batch, 21, hidden]
        # attn_weights: [batch, 21, seq_len]

        # 4. Classification
        logits = self.output_proj(attended).squeeze(-1)  # [batch, 21]
        probs = self.sigmoid(logits)

        return logits, probs, attn_weights

    def get_topic_attention(self, input_ids, attention_mask, tokens):
        """
        Visualize attention: Xem model chú ý vào từ nào cho topic nào
        """
        _, _, attn_weights = self.forward(input_ids, attention_mask)

        # attn_weights: [batch, 21, seq_len]
        for topic_idx in range(21):
            weights = attn_weights[0, topic_idx].detach().cpu().numpy()

            # Top attended tokens
            top_indices = weights.argsort()[-5:][::-1]
            print(f"\nTopic {topic_idx + 1}:")
            for idx in top_indices:
                print(f"  {tokens[idx]}: {weights[idx]:.3f}")
```

### 5.3 Label-wise Attention Visualization

```python
def visualize_attention(model, conversation, tokenizer):
    """
    Visualize attention weights cho mỗi topic
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Tokenize
    inputs = tokenizer(conversation, return_tensors='pt', max_length=256)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # Get attention
    with torch.no_grad():
        _, probs, attn_weights = model(
            inputs['input_ids'],
            inputs['attention_mask']
        )

    # Plot
    fig, axes = plt.subplots(3, 7, figsize=(20, 10))

    for i, ax in enumerate(axes.flat):
        if i >= 21:
            break

        weights = attn_weights[0, i].cpu().numpy()

        # Chỉ lấy top tokens
        top_k = 10
        top_indices = weights.argsort()[-top_k:][::-1]
        top_tokens = [tokens[idx][:10] for idx in top_indices]
        top_weights = [weights[idx] for idx in top_indices]

        ax.barh(range(top_k), top_weights)
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(top_tokens)
        ax.set_title(f"Topic {i+1}: {probs[0,i]:.2f}")

    plt.tight_layout()
    plt.savefig('attention_visualization.png')
```

### 5.4 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Interpretable (biết model chú ý từ nào) | ❌ Cần define topic descriptions tốt |
| ✅ Topic-aware representation | ❌ Computational cost cao hơn |
| ✅ F1 ~0.82-0.87 | ❌ Attention có thể noisy |
| ✅ Có thể debug dễ dàng | ❌ Không tốt bằng LLM |

---

## 6. PHƯƠNG PHÁP 4: QLoRA FINE-TUNED LLM

### 6.1 Tổng quan

Fine-tune Large Language Model (Qwen 2.5-7B) với QLoRA để giảm VRAM.

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT PROMPT                             │
│                                                                  │
│  "### Hội thoại:                                                │
│   [1]Khách_hàng: mạng chậm quá, cước cao...                     │
│   [2]Bot: Vâng ạ...                                              │
│                                                                  │
│   ### Danh sách topics:                                          │
│   1. Tư vấn  2. Đăng ký  ... 21. Nâng cấp                       │
│                                                                  │
│   ### Phân tích từng bước và liệt kê các topics:                │
│   "                                                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    QWEN 2.5-7B-INSTRUCT                          │
│                                                                  │
│    ┌─────────────────────────────────────────────────────┐      │
│    │  Original weights: FROZEN (4-bit quantized)         │      │
│    │  - 7 billion parameters                             │      │
│    │  - NF4 quantization → ~4GB VRAM                     │      │
│    └─────────────────────────────────────────────────────┘      │
│                         +                                        │
│    ┌─────────────────────────────────────────────────────┐      │
│    │  LoRA adapters: TRAINABLE                           │      │
│    │  - rank=16, alpha=32                                │      │
│    │  - ~0.1% parameters trainable                       │      │
│    │  - ~100MB additional                                │      │
│    └─────────────────────────────────────────────────────┘      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CHAIN-OF-THOUGHT OUTPUT                       │
│                                                                  │
│  "Phân tích:                                                     │
│   - Khách nói 'mạng chậm' → liên quan CLDV (14)                 │
│   - Khách hỏi 'cước cao' → liên quan Cước (16)                  │
│                                                                  │
│   Kết luận: [14, 16]"                                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PARSE OUTPUT                                  │
│                    Extract labels từ response                    │
│                    [14, 16] → multi-hot                          │
└─────────────────────────────────────────────────────────────────┘
```

### 6.2 QLoRA Explained

```
┌─────────────────────────────────────────────────────────────────┐
│                    WHAT IS QLoRA?                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  FULL FINE-TUNING (không khả thi cho 7B model):                │
│  ┌─────────────────────────────────────────────────────┐        │
│  │  W_new = W_original + ΔW                            │        │
│  │  - Cần train toàn bộ ΔW (7B params)                │        │
│  │  - VRAM: ~30GB (FP16) hoặc ~60GB (FP32)            │        │
│  └─────────────────────────────────────────────────────┘        │
│                                                                  │
│  LoRA (Low-Rank Adaptation):                                    │
│  ┌─────────────────────────────────────────────────────┐        │
│  │  W_new = W_original + B × A                         │        │
│  │                                                      │        │
│  │  Thay vì train ΔW [d × k], ta train:                │        │
│  │  - A: [r × k] với r << d (rank nhỏ)                │        │
│  │  - B: [d × r]                                       │        │
│  │                                                      │        │
│  │  Ví dụ: d=4096, k=4096, r=16                        │        │
│  │  - ΔW: 16.7M params                                 │        │
│  │  - A+B: 131K params (giảm 99.2%!)                   │        │
│  └─────────────────────────────────────────────────────┘        │
│                                                                  │
│  QLoRA = Quantization + LoRA:                                   │
│  ┌─────────────────────────────────────────────────────┐        │
│  │  1. Quantize W_original xuống 4-bit (NF4)          │        │
│  │     - 7B params × 4 bits = ~3.5GB                   │        │
│  │                                                      │        │
│  │  2. Train LoRA adapters ở FP16/BF16                 │        │
│  │     - ~100MB additional                             │        │
│  │                                                      │        │
│  │  Total VRAM: ~6-8GB (chạy được trên RTX 3060!)     │        │
│  └─────────────────────────────────────────────────────┘        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 6.3 Code Implementation

```python
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)
from trl import SFTTrainer

class QLoRAClassifier:
    """
    QLoRA fine-tuned LLM cho multi-label classification
    """

    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct"):
        self.model_name = model_name
        self.topic_list = [
            "Tư vấn", "Đăng ký", "Gia hạn", "Bổ sung", "Thay đổi",
            "Di chuyển", "Tạm dừng", "Khôi phục", "Thanh lý", "Chuyển đổi",
            "Chuyển nhượng", "Hủy", "Khác", "CLDV", "CLM", "Cước",
            "Hóa đơn", "CLPV", "Báo hỏng", "Khuyến mại", "Nâng cấp"
        ]

        self._setup_model()

    def _setup_model(self):
        """Setup 4-bit quantized model với LoRA"""

        # 4-bit quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # NormalFloat4
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True  # Nested quantization
        )

        # Load quantized model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )

        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)

        # LoRA config
        lora_config = LoraConfig(
            r=16,  # Rank
            lora_alpha=32,  # Scaling factor
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
                "gate_proj", "up_proj", "down_proj"  # MLP
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )

        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Print trainable params
        self.model.print_trainable_parameters()
        # Output: "trainable params: 13,631,488 || all params: 7,615,616,000 || trainable%: 0.18"

    def format_prompt(self, conversation: str, include_answer=False, labels=None):
        """
        Format conversation thành prompt cho LLM
        """
        topic_list_str = "\n".join([
            f"{i+1}. {topic}" for i, topic in enumerate(self.topic_list)
        ])

        prompt = f"""### Nhiệm vụ:
Phân tích đoạn hội thoại sau và xác định TẤT CẢ các chủ đề mà khách hàng đề cập.

### Danh sách 21 chủ đề:
{topic_list_str}

### Hội thoại cần phân tích:
{conversation}

### Yêu cầu:
1. Đọc kỹ từng tin nhắn của khách hàng
2. Xác định TỪNG vấn đề/yêu cầu riêng biệt
3. Liệt kê TẤT CẢ các chủ đề liên quan (có thể nhiều hơn 1)
4. Trả lời theo format: [số1, số2, ...]

### Phân tích:"""

        if include_answer and labels:
            labels_str = ", ".join([str(l) for l in sorted(labels)])
            answer = f"""
Phân tích từng vấn đề:
{self._generate_analysis(conversation, labels)}

Kết luận: [{labels_str}]"""
            return prompt + answer

        return prompt

    def _generate_analysis(self, conversation, labels):
        """Generate CoT analysis cho training"""
        analysis = []
        for label in labels:
            topic = self.topic_list[label - 1]
            analysis.append(f"- Khách hàng đề cập vấn đề liên quan đến {topic} → Label {label}")
        return "\n".join(analysis)

    def prepare_training_data(self, data):
        """
        Prepare data cho SFT training
        """
        formatted_data = []

        for item in data:
            prompt = self.format_prompt(
                item['conversation'],
                include_answer=True,
                labels=item['labels_1based']
            )
            formatted_data.append({"text": prompt})

        return formatted_data

    def train(self, train_data, val_data, output_dir="./qlora_classifier"):
        """
        Fine-tune với SFTTrainer
        """
        # Prepare data
        train_formatted = self.prepare_training_data(train_data)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            warmup_ratio=0.1,
            logging_steps=10,
            save_strategy="epoch",
            fp16=True,
            optim="paged_adamw_8bit",  # Memory-efficient optimizer
        )

        # SFT Trainer
        trainer = SFTTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_formatted,
            tokenizer=self.tokenizer,
            max_seq_length=512,
            dataset_text_field="text"
        )

        trainer.train()

        # Save LoRA weights only
        self.model.save_pretrained(output_dir)

    def predict(self, conversation: str) -> list:
        """
        Inference: predict labels cho conversation
        """
        prompt = self.format_prompt(conversation)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Generate
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,  # Low temp cho consistent output
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse labels từ response
        labels = self._parse_labels(response)

        return labels

    def _parse_labels(self, response: str) -> list:
        """
        Extract labels từ LLM response

        Response format: "... Kết luận: [14, 16]"
        """
        import re

        # Tìm pattern [số1, số2, ...]
        match = re.search(r'\[([0-9,\s]+)\]', response)

        if match:
            labels_str = match.group(1)
            labels = [int(x.strip()) for x in labels_str.split(',') if x.strip().isdigit()]
            # Validate range
            labels = [l for l in labels if 1 <= l <= 21]
            return labels

        return []
```

### 6.4 Chain-of-Thought Enhancement

```python
class CoTQLoRAClassifier(QLoRAClassifier):
    """
    Enhanced với detailed Chain-of-Thought
    """

    def format_prompt_cot(self, conversation: str):
        """
        Prompt với CoT reasoning
        """
        return f"""### Nhiệm vụ:
Phân tích đoạn hội thoại VNPT và xác định các chủ đề khách hàng đề cập.

### Hội thoại:
{conversation}

### Hướng dẫn phân tích step-by-step:

**Bước 1: Tách riêng từng tin nhắn của khách hàng**
(Chỉ phân tích tin nhắn có prefix "Khách_hàng:")

**Bước 2: Với mỗi tin nhắn, xác định:**
- Khách đang nói về vấn đề gì?
- Có keyword nào rõ ràng không?
- Thuộc topic nào trong 21 topics?

**Bước 3: Tổng hợp tất cả topics unique**

### Danh sách 21 topics với keywords:
1. Tư vấn - hỏi thông tin, tư vấn, cho hỏi
2. Đăng ký - đăng ký mới, lắp đặt, mở mới
3. Gia hạn - gia hạn, tiếp tục sử dụng
4. Bổ sung - thêm, bổ sung dịch vụ
5. Thay đổi - đổi gói, đổi địa chỉ, thay đổi
6. Di chuyển - chuyển địa điểm, dọn nhà
7. Tạm dừng - tạm dừng, pause, nghỉ
8. Khôi phục - mở lại, khôi phục, kích hoạt lại
9. Thanh lý - thanh lý, kết thúc hợp đồng
10. Chuyển đổi - chuyển từ...sang, convert
11. Chuyển nhượng - đổi chủ, chuyển tên
12. Hủy - hủy dịch vụ, không dùng nữa
13. Khác - vấn đề khác
14. CLDV - internet chậm, lag, mất mạng, wifi yếu
15. CLM - sóng 4G/5G kém, mất sóng di động
16. Cước - cước cao, phí, tiền, thanh toán
17. Hóa đơn - hóa đơn, bill, xuất hóa đơn
18. CLPV - thái độ nhân viên, phục vụ tệ
19. Báo hỏng - modem hỏng, đầu thu hư, thiết bị chết
20. Khuyến mại - khuyến mãi, giảm giá, ưu đãi
21. Nâng cấp - nâng gói, tăng tốc độ, upgrade

### Bắt đầu phân tích:"""
```

### 6.5 Self-Consistency (Voting)

```python
class SelfConsistencyClassifier:
    """
    Generate nhiều lần và vote để giảm variance
    """

    def __init__(self, base_model, num_samples=5):
        self.model = base_model
        self.num_samples = num_samples

    def predict(self, conversation: str) -> list:
        """
        Predict với self-consistency voting
        """
        all_predictions = []

        # Generate nhiều lần với temperature cao hơn
        for _ in range(self.num_samples):
            labels = self.model.predict_with_temperature(
                conversation,
                temperature=0.7
            )
            all_predictions.append(set(labels))

        # Vote: label xuất hiện >= 50% số lần
        label_counts = {}
        for pred in all_predictions:
            for label in pred:
                label_counts[label] = label_counts.get(label, 0) + 1

        threshold = self.num_samples / 2
        final_labels = [
            label for label, count in label_counts.items()
            if count >= threshold
        ]

        return sorted(final_labels)
```

### 6.6 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ F1 cao nhất (0.88-0.92) | ❌ Inference chậm (~2-5s/sample) |
| ✅ Hiểu context tốt | ❌ Cần GPU 8GB+ |
| ✅ Chain-of-Thought interpretable | ❌ Training phức tạp |
| ✅ Few-shot learning tốt | ❌ Output parsing có thể fail |
| ✅ Xử lý conversation dài | ❌ Chi phí cao hơn encoder models |

---

## 7. PHƯƠNG PHÁP 5: HYBRID ENSEMBLE

### 7.1 Tổng quan

Kết hợp encoder model (nhanh) + LLM (chính xác) với confidence-based routing.

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT                                    │
│                    Conversation text                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                STAGE 1: FAST ENCODER                             │
│                (PhoBERT + CrossAttention)                        │
│                                                                  │
│                Inference time: ~50ms                             │
│                Output: 21 probabilities + confidence             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │
              ┌───────────────┴───────────────┐
              │                               │
              ▼                               ▼
     ┌─────────────────┐           ┌─────────────────┐
     │  HIGH CONFIDENCE │           │  LOW CONFIDENCE  │
     │    (> 0.8)       │           │    (< 0.8)       │
     │                  │           │                  │
     │  ~70% samples    │           │  ~30% samples    │
     │  → Use directly  │           │  → Call LLM      │
     └─────────────────┘           └─────────────────┘
              │                               │
              │                               ▼
              │               ┌─────────────────────────────────┐
              │               │      STAGE 2: LLM REFINEMENT    │
              │               │      (GPT-4o hoặc Qwen)         │
              │               │                                  │
              │               │      - Chain-of-Thought         │
              │               │      - Self-Consistency (3x)    │
              │               │      - Inference: ~3s           │
              │               └─────────────────────────────────┘
              │                               │
              └───────────────┬───────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FINAL ENSEMBLE                               │
│                                                                  │
│   Option A: LLM override (khi gọi LLM)                          │
│   Option B: Weighted average                                     │
│   Option C: Confidence-based selection                           │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 Code Implementation

```python
class HybridEnsemble:
    """
    Hybrid: Fast encoder + LLM refinement
    """

    def __init__(self, encoder_model, llm_model, confidence_threshold=0.8):
        self.encoder = encoder_model  # PhoBERT-based
        self.llm = llm_model  # QLoRA hoặc API (GPT-4o)
        self.threshold = confidence_threshold

        # Statistics
        self.stats = {
            "total": 0,
            "encoder_only": 0,
            "llm_called": 0
        }

    def calculate_confidence(self, probs):
        """
        Tính confidence score từ probabilities

        Confidence cao khi:
        - Probabilities gần 0 hoặc 1 (rõ ràng)
        - Ít labels có prob trong vùng uncertain (0.3-0.7)
        """
        # Đếm số labels uncertain
        uncertain_count = ((probs > 0.3) & (probs < 0.7)).sum().item()

        # Tính entropy-based confidence
        entropy = -torch.sum(
            probs * torch.log(probs + 1e-10) +
            (1-probs) * torch.log(1-probs + 1e-10)
        )

        # Normalize
        max_entropy = 21 * torch.log(torch.tensor(2.0))
        confidence = 1 - (entropy / max_entropy)

        # Penalty cho uncertain labels
        confidence = confidence - 0.1 * uncertain_count

        return max(0, confidence.item())

    def predict(self, conversation: str) -> dict:
        """
        Predict với hybrid approach
        """
        self.stats["total"] += 1

        # Stage 1: Fast encoder
        encoder_probs = self.encoder.predict_proba(conversation)
        confidence = self.calculate_confidence(encoder_probs)

        result = {
            "encoder_probs": encoder_probs,
            "encoder_labels": (encoder_probs > 0.5).nonzero().squeeze().tolist(),
            "confidence": confidence,
            "used_llm": False
        }

        # Check confidence
        if confidence >= self.threshold:
            self.stats["encoder_only"] += 1
            result["final_labels"] = result["encoder_labels"]
        else:
            # Stage 2: LLM refinement
            self.stats["llm_called"] += 1

            llm_labels = self.llm.predict_with_self_consistency(
                conversation,
                num_samples=3
            )

            result["llm_labels"] = llm_labels
            result["used_llm"] = True

            # Ensemble strategy
            result["final_labels"] = self._ensemble(
                result["encoder_labels"],
                llm_labels,
                encoder_probs
            )

        return result

    def _ensemble(self, encoder_labels, llm_labels, encoder_probs):
        """
        Ensemble encoder và LLM predictions

        Strategy: Trust LLM more, but keep encoder high-confidence predictions
        """
        encoder_set = set(encoder_labels)
        llm_set = set(llm_labels)

        final = set()

        # 1. Labels cả 2 đều predict → chắc chắn đúng
        final.update(encoder_set & llm_set)

        # 2. LLM-only labels → trust LLM
        final.update(llm_set - encoder_set)

        # 3. Encoder-only với high prob (>0.7) → có thể đúng
        for label in encoder_set - llm_set:
            if encoder_probs[label] > 0.7:
                final.add(label)

        return sorted(list(final))

    def print_stats(self):
        """In thống kê sử dụng"""
        print(f"Total predictions: {self.stats['total']}")
        print(f"Encoder only: {self.stats['encoder_only']} ({100*self.stats['encoder_only']/self.stats['total']:.1f}%)")
        print(f"LLM called: {self.stats['llm_called']} ({100*self.stats['llm_called']/self.stats['total']:.1f}%)")
```

### 7.3 Uncertainty Estimation

```python
class UncertaintyEstimator:
    """
    Ước lượng uncertainty để quyết định khi nào cần LLM
    """

    def __init__(self, model, num_mc_samples=10):
        self.model = model
        self.num_samples = num_mc_samples

    def monte_carlo_dropout(self, conversation):
        """
        MC Dropout: Bật dropout lúc inference, predict nhiều lần
        Variance cao → uncertainty cao
        """
        self.model.train()  # Bật dropout

        all_probs = []
        with torch.no_grad():
            for _ in range(self.num_samples):
                probs = self.model.predict_proba(conversation)
                all_probs.append(probs)

        self.model.eval()

        # Stack và tính variance
        all_probs = torch.stack(all_probs)  # [num_samples, 21]

        mean_probs = all_probs.mean(dim=0)
        variance = all_probs.var(dim=0)

        # Uncertainty = average variance
        uncertainty = variance.mean().item()

        return mean_probs, uncertainty

    def should_call_llm(self, uncertainty, threshold=0.1):
        """
        Quyết định có nên gọi LLM không
        """
        return uncertainty > threshold
```

### 7.4 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ F1 cao nhất (0.92-0.95) | ❌ Phức tạp nhất |
| ✅ Tiết kiệm cost (chỉ 30% cần LLM) | ❌ Cần maintain 2 models |
| ✅ Fast cho easy cases | ❌ Latency variable |
| ✅ Best of both worlds | ❌ Tuning threshold khó |

---

## 8. PHƯƠNG PHÁP 6: DIALOGUE GCN (Graph Convolutional Network)

### 8.1 Tổng quan

DialogueGCN mô hình hóa hội thoại dưới dạng **đồ thị (graph)**, trong đó mỗi utterance là một node, và các edges thể hiện quan hệ giữa các utterance (cùng speaker, liền kề, v.v.). Graph Neural Network sau đó lan truyền thông tin qua các edges để mỗi node "hiểu" ngữ cảnh toàn bộ cuộc hội thoại.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    DIALOGUE → GRAPH CONSTRUCTION                     │
│                                                                      │
│  Conversation:                                                       │
│  [1]Khách_hàng: mạng chậm, modem hỏng rồi                          │
│  [2]Bot: Dạ vâng, cho Bot xin thông tin ạ                            │
│  [3]Khách_hàng: cước tháng này sao cao quá                           │
│  [4]Tư_vấn_viên: Dạ chào anh/chị, em kiểm tra giúp ạ               │
│                                                                      │
│                    ↓ Build Graph ↓                                    │
│                                                                      │
│        ┌─────────────────────────────────────────────┐              │
│        │           GRAPH STRUCTURE                     │              │
│        │                                               │              │
│        │    (n1: Khách)──sequential──(n2: Bot)          │              │
│        │        │ \                    │                │              │
│        │   same_speaker          sequential             │              │
│        │        │   \                  │                │              │
│        │    (n3: Khách)──sequential──(n4: TVV)          │              │
│        │                                               │              │
│        │   Edge types:                                  │              │
│        │   ─── sequential: liền kề nhau                │              │
│        │   ─── same_speaker: cùng người nói             │              │
│        │   ─── window: trong cửa sổ context (±2)        │              │
│        └─────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    GCN MESSAGE PASSING                                │
│                                                                      │
│  Round 1: Mỗi node thu thập thông tin từ neighbors                  │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  h_i^(1) = ReLU( Σ_j  W_r · h_j^(0) + b )                  │   │
│  │                  j∈N(i)                                       │   │
│  │                                                               │   │
│  │  Trong đó:                                                    │   │
│  │  - h_j^(0): embedding ban đầu của node j (từ PhoBERT)       │   │
│  │  - W_r: weight matrix cho edge type r                         │   │
│  │  - N(i): tập neighbors của node i                             │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  Round 2: Tiếp tục lan truyền → mỗi node "biết" context 2 bước     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  h_i^(2) = ReLU( Σ_j  W_r · h_j^(1) + b )                  │   │
│  │                                                               │   │
│  │  Sau 2 rounds, node 1 (Khách: mạng chậm) đã "biết" info     │   │
│  │  từ node 3 (Khách: cước cao) qua cùng speaker edge           │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    GRAPH-LEVEL READOUT                                │
│                                                                      │
│  Thu gọn toàn bộ graph thành 1 vector:                               │
│                                                                      │
│  g = READOUT({h_1^(L), h_2^(L), ..., h_n^(L)})                     │
│                                                                      │
│  Methods:                                                            │
│  - Mean pooling: g = mean(h_i)                                       │
│  - Attention pooling: g = Σ α_i · h_i  (học attention weights)      │
│  - Max pooling: g = max(h_i) theo từng dimension                     │
│                                                                      │
│  Output: g ∈ R^hidden → Linear(hidden, 21) → Sigmoid → predictions  │
└─────────────────────────────────────────────────────────────────────┘
```

### 8.2 Code Implementation

```python
import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv, global_mean_pool
from transformers import AutoModel, AutoTokenizer

class DialogueGCN(nn.Module):
    """
    Graph Convolutional Network cho Dialogue Classification

    Mỗi utterance = 1 node
    Edges: sequential, same_speaker, context_window
    """

    def __init__(
        self,
        num_labels=21,
        hidden_size=256,
        num_relations=3,   # 3 loại edge
        num_gcn_layers=2,
        dropout=0.2
    ):
        super().__init__()

        # ===== NODE ENCODER (PhoBERT) =====
        self.node_encoder = AutoModel.from_pretrained("vinai/phobert-base")
        self.bert_hidden = self.node_encoder.config.hidden_size  # 768
        self.node_proj = nn.Linear(self.bert_hidden, hidden_size)

        # ===== SPEAKER EMBEDDING =====
        # 3 speakers: Khách_hàng, Bot, Tư_vấn_viên
        self.speaker_emb = nn.Embedding(3, hidden_size)

        # Combine node + speaker
        self.combine = nn.Linear(hidden_size * 2, hidden_size)

        # ===== RELATIONAL GCN LAYERS =====
        # R-GCN: GCN với edge types khác nhau
        self.gcn_layers = nn.ModuleList()
        for _ in range(num_gcn_layers):
            self.gcn_layers.append(
                RGCNConv(
                    in_channels=hidden_size,
                    out_channels=hidden_size,
                    num_relations=num_relations
                )
            )

        # ===== ATTENTION READOUT =====
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

        # ===== CLASSIFIER =====
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels)
        )

        self.sigmoid = nn.Sigmoid()

    def build_graph(self, utterances, speakers):
        """
        Xây dựng graph từ conversation

        Args:
            utterances: list of str (text của mỗi utterance)
            speakers: list of int (speaker id: 0,1,2)

        Returns:
            edge_index: [2, num_edges] - cặp (source, target)
            edge_type: [num_edges] - loại edge (0,1,2)
        """
        n = len(utterances)
        edges_src = []
        edges_dst = []
        edge_types = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                # Type 0: Sequential (liền kề)
                if abs(i - j) == 1:
                    edges_src.append(i)
                    edges_dst.append(j)
                    edge_types.append(0)

                # Type 1: Same speaker
                elif speakers[i] == speakers[j]:
                    edges_src.append(i)
                    edges_dst.append(j)
                    edge_types.append(1)

                # Type 2: Context window (cách ≤ 2)
                elif abs(i - j) <= 2:
                    edges_src.append(i)
                    edges_dst.append(j)
                    edge_types.append(2)

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        edge_type = torch.tensor(edge_types, dtype=torch.long)

        return edge_index, edge_type

    def forward(self, utterance_ids, utterance_masks, speakers, batch_idx):
        """
        Forward pass

        Args:
            utterance_ids: [total_utterances, seq_len] - token ids
            utterance_masks: [total_utterances, seq_len]
            speakers: [total_utterances] - speaker ids
            batch_idx: [total_utterances] - batch index cho mỗi utterance
        """
        # 1. Encode nodes
        bert_out = self.node_encoder(utterance_ids, utterance_masks)
        node_emb = self.node_proj(bert_out.last_hidden_state[:, 0, :])

        # 2. Add speaker info
        spk_emb = self.speaker_emb(speakers)
        node_emb = self.combine(torch.cat([node_emb, spk_emb], dim=-1))

        # 3. Build graph edges (per conversation in batch)
        # ... (xây dựng edges cho từng conversation)

        # 4. GCN message passing
        for gcn in self.gcn_layers:
            node_emb = torch.relu(gcn(node_emb, edge_index, edge_type))

        # 5. Attention readout (per graph)
        attn_scores = self.attention(node_emb).squeeze(-1)
        attn_weights = torch.softmax(attn_scores, dim=0)
        graph_emb = (attn_weights.unsqueeze(-1) * node_emb).sum(dim=0)

        # 6. Classification
        logits = self.classifier(graph_emb)
        probs = self.sigmoid(logits)

        return logits, probs
```

### 8.3 Tại sao Graph phù hợp cho Dialogue?

```
                    Sequential Model (GRU/Transformer):
                    n1 → n2 → n3 → n4
                    Chỉ thấy thứ tự thời gian

                    Graph Model (DialogueGCN):
                    n1 ←→ n2 ←→ n3 ←→ n4    (sequential)
                    n1 ←──────→ n3             (same speaker: Khách)
                    n2 ←──────→ n4             (context window)

                    → Graph cho phép n1 trực tiếp "nói chuyện" với n3
                      vì cùng là Khách_hàng, không cần qua n2 (Bot)
                    → Đặc biệt quan trọng khi khách hàng nói nhiều vấn đề
                      ở các turn khác nhau!
```

### 8.4 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Mô hình hóa quan hệ speaker tự nhiên | ❌ Cần thư viện PyG (torch_geometric) |
| ✅ Linh hoạt: thêm edge types dễ dàng | ❌ Batch processing phức tạp |
| ✅ Không bị giới hạn sequence length | ❌ Hiệu quả phụ thuộc graph design |
| ✅ F1 ~0.82-0.87 | ❌ Training khó converge hơn |

---

## 9. PHƯƠNG PHÁP 7: RAG-BASED CLASSIFICATION (Retrieval-Augmented Generation)

### 9.1 Tổng quan

RAG tìm các cuộc hội thoại tương tự trong database, sử dụng labels của chúng làm gợi ý cho việc phân loại cuộc hội thoại mới.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    OFFLINE PHASE: BUILD INDEX                        │
│                                                                      │
│  Training data (200 conversations)                                   │
│       │                                                              │
│       ▼                                                              │
│  ┌─────────────────────────────────────────────┐                    │
│  │    EMBEDDING MODEL (PhoBERT / Sentence-BERT) │                    │
│  │    Encode mỗi conversation → vector 768d     │                    │
│  └─────────────────────────────────────────────┘                    │
│       │                                                              │
│       ▼                                                              │
│  ┌─────────────────────────────────────────────┐                    │
│  │    VECTOR DATABASE (FAISS / ChromaDB)        │                    │
│  │                                               │                    │
│  │    Index:                                     │                    │
│  │    conv_001 → [0.12, -0.34, ...] labels:[14] │                    │
│  │    conv_002 → [0.56, 0.23, ...]  labels:[2,3]│                    │
│  │    conv_003 → [-0.11, 0.78, ...] labels:[16] │                    │
│  │    ...                                        │                    │
│  └─────────────────────────────────────────────┘                    │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    ONLINE PHASE: CLASSIFY NEW INPUT                  │
│                                                                      │
│  New conversation: "Khách: mạng chậm, cước cao..."                  │
│       │                                                              │
│       ▼                                                              │
│  ┌────────────────────┐                                              │
│  │  Encode → vector    │                                              │
│  └────────────────────┘                                              │
│       │                                                              │
│       ▼                                                              │
│  ┌────────────────────────────────────────────┐                     │
│  │  RETRIEVAL: Tìm top-K conversations tương tự │                     │
│  │                                                │                     │
│  │  Similar 1 (sim=0.92): labels=[14,16]          │                     │
│  │  Similar 2 (sim=0.88): labels=[14,19]          │                     │
│  │  Similar 3 (sim=0.85): labels=[14,16,19]       │                     │
│  └────────────────────────────────────────────┘                     │
│       │                                                              │
│       ▼                                                              │
│  ┌────────────────────────────────────────────────────┐             │
│  │  GENERATION: Xây dựng prompt với retrieved examples │             │
│  │                                                      │             │
│  │  "Dưới đây là các ví dụ tương tự:                    │             │
│  │   Ví dụ 1: [conversation] → Labels: [14, 16]         │             │
│  │   Ví dụ 2: [conversation] → Labels: [14, 19]         │             │
│  │   ...                                                 │             │
│  │   Hãy phân loại conversation sau: [new conversation]  │             │
│  │  "                                                    │             │
│  │                                                      │             │
│  │  → Gửi prompt tới LLM (GPT-4o / Qwen)               │             │
│  └────────────────────────────────────────────────────┘             │
│       │                                                              │
│       ▼                                                              │
│  ┌──────────────────────┐                                            │
│  │  LLM Output:          │                                            │
│  │  Labels: [14, 16, 19] │                                            │
│  └──────────────────────┘                                            │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 9.2 Code Implementation

```python
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class RAGClassifier:
    """
    Retrieval-Augmented Generation cho multi-label classification
    """

    def __init__(self, embedding_model="keepitreal/vietnamese-sbert", top_k=5):
        self.encoder = SentenceTransformer(embedding_model)
        self.top_k = top_k

        # Storage
        self.conversations = []     # raw text
        self.labels = []            # labels cho mỗi conversation
        self.index = None           # FAISS index

    def build_index(self, data):
        """
        Build FAISS index từ training data

        FAISS (Facebook AI Similarity Search):
        - Tìm kiếm vector tương tự cực nhanh
        - Support hàng triệu vectors
        """
        self.conversations = [item['conversation'] for item in data]
        self.labels = [item['labels_1based'] for item in data]

        # Encode all conversations → vectors
        embeddings = self.encoder.encode(
            self.conversations,
            show_progress_bar=True,
            batch_size=32
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Normalize cho cosine similarity
        faiss.normalize_L2(embeddings)

        # Build FAISS index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner Product = Cosine (sau normalize)
        self.index.add(embeddings)

        print(f"Index built: {self.index.ntotal} conversations, dim={dim}")

    def retrieve(self, query_conversation: str):
        """
        Tìm top-K conversations tương tự

        Returns:
            list of (conversation, labels, similarity_score)
        """
        # Encode query
        query_emb = self.encoder.encode([query_conversation])
        query_emb = np.array(query_emb, dtype=np.float32)
        faiss.normalize_L2(query_emb)

        # Search
        scores, indices = self.index.search(query_emb, self.top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                "conversation": self.conversations[idx],
                "labels": self.labels[idx],
                "similarity": float(score)
            })

        return results

    def build_prompt(self, query_conversation: str, retrieved: list) -> str:
        """
        Xây dựng prompt với retrieved examples cho LLM
        """
        examples_str = ""
        for i, item in enumerate(retrieved):
            labels_str = ", ".join([str(l) for l in item['labels']])
            # Cắt ngắn conversation cho prompt không quá dài
            conv_short = item['conversation'][:300] + "..."
            examples_str += f"""
Ví dụ {i+1} (similarity: {item['similarity']:.2f}):
Hội thoại: {conv_short}
Labels: [{labels_str}]
"""

        prompt = f"""### Nhiệm vụ:
Phân loại multi-label cho hội thoại VNPT. Dựa trên các ví dụ tương tự dưới đây.

### Các ví dụ tương tự từ database:
{examples_str}

### Hội thoại cần phân loại:
{query_conversation}

### Phân tích và đưa ra labels (format: [số1, số2, ...]):"""

        return prompt

    def classify(self, conversation: str, llm_client) -> list:
        """
        Full pipeline: Retrieve → Build prompt → Call LLM
        """
        # 1. Retrieve
        retrieved = self.retrieve(conversation)

        # 2. Build prompt
        prompt = self.build_prompt(conversation, retrieved)

        # 3. Call LLM
        response = llm_client.generate(prompt)

        # 4. Parse labels
        labels = self._parse_labels(response)

        return labels

    def classify_voting(self, conversation: str) -> list:
        """
        Classify không cần LLM: Vote từ retrieved neighbors
        (Đơn giản hơn, không tốn API cost)
        """
        retrieved = self.retrieve(conversation)

        # Weighted voting
        label_scores = {}
        for item in retrieved:
            weight = item['similarity']
            for label in item['labels']:
                label_scores[label] = label_scores.get(label, 0) + weight

        # Threshold: label cần ít nhất 50% tổng weight
        total_weight = sum(item['similarity'] for item in retrieved)
        threshold = total_weight * 0.3

        final_labels = [
            label for label, score in label_scores.items()
            if score >= threshold
        ]

        return sorted(final_labels)
```

### 9.3 Khi nào RAG hiệu quả?

```
✅ TỐT KHI:
- Có nhiều conversations tương tự trong database
- Topics có patterns rõ ràng (keywords cụ thể)
- Data liên tục được bổ sung (chỉ cần add vào index)
- Cần giải thích "tại sao predict label này" (chỉ ra ví dụ tương tự)

❌ KHÔNG TỐT KHI:
- Conversation mới rất khác biệt so với database
- Labels phụ thuộc vào ngữ cảnh tinh tế (không chỉ keywords)
- Database quá nhỏ (< 100 samples)
```

### 9.4 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Không cần training (zero-shot ready) | ❌ Phụ thuộc chất lượng database |
| ✅ Dễ update: thêm data = thêm vào index | ❌ Cần LLM API cho generation |
| ✅ Interpretable: "vì giống ví dụ X" | ❌ Latency cao (retrieve + LLM) |
| ✅ F1 ~0.85-0.90 | ❌ Không generalize tốt cho edge cases |

---

## 10. PHƯƠNG PHÁP 8: CONTRASTIVE LEARNING

### 10.1 Tổng quan

Contrastive Learning huấn luyện model bằng cách **kéo các conversations cùng labels lại gần nhau** và **đẩy các conversations khác labels ra xa** trong không gian embedding.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CONTRASTIVE LEARNING CONCEPT                      │
│                                                                      │
│  Embedding Space (2D visualization):                                 │
│                                                                      │
│  TRƯỚC training:                    SAU training:                    │
│  (embeddings lộn xộn)              (cùng label → gần nhau)          │
│                                                                      │
│    △ ○ □ △                           △ △ △                           │
│  ○ □ △ ○ □                           △ △                             │
│    △ ○ □ ○                                                           │
│  □ △ ○ □ △                              ○ ○ ○                        │
│                                         ○ ○                          │
│  △ = CLDV                                                            │
│  ○ = Cước                                  □ □ □                     │
│  □ = Đăng ký                               □ □                      │
│                                                                      │
│  → Sau training, cùng cluster → classifier dễ phân biệt hơn        │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 10.2 Supervised Contrastive Loss

```
┌─────────────────────────────────────────────────────────────────────┐
│                    SUPERVISED CONTRASTIVE LOSS                        │
│                                                                      │
│  Cho 1 batch conversations:                                          │
│                                                                      │
│  Anchor:   conv_A  (labels: [14, 16])                                │
│  Positive: conv_P  (labels: [14, 16])  ← chia sẻ labels             │
│  Negative: conv_N  (labels: [2, 3])    ← labels khác                │
│                                                                      │
│  Loss = -log[ exp(sim(A,P)/τ) / (exp(sim(A,P)/τ) + exp(sim(A,N)/τ))]│
│                                                                      │
│  Trong đó:                                                           │
│  - sim(A,P) = cosine similarity giữa anchor và positive             │
│  - τ (temperature) = 0.07 (scale gradients)                         │
│                                                                      │
│  → Loss THẤP khi: sim(A,P) CAO và sim(A,N) THẤP                    │
│  → Model học "CLDV+Cước" khác với "Đăng ký+Gia hạn"                │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    MULTI-LABEL CONTRASTIVE                           │
│                                                                      │
│  Vấn đề: Multi-label → 2 conversations có thể PARTIALLY overlap    │
│                                                                      │
│  conv_A: labels [14, 16]                                             │
│  conv_B: labels [14, 19]   ← overlap label 14                       │
│  conv_C: labels [2, 3]     ← hoàn toàn khác                         │
│                                                                      │
│  Solution: Tính label similarity = IoU (Intersection over Union)     │
│                                                                      │
│  sim_labels(A,B) = |{14}| / |{14,16,19}| = 1/3 = 0.33              │
│  sim_labels(A,C) = |{}|  / |{14,16,2,3}| = 0/4 = 0.00              │
│                                                                      │
│  → Dùng sim_labels làm soft weight cho contrastive loss             │
│  → B không hoàn toàn positive cũng không hoàn toàn negative         │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 10.3 Code Implementation

```python
class ContrastiveDialogueClassifier(nn.Module):
    """
    Two-stage training:
    Stage 1: Contrastive learning → tốt embedding space
    Stage 2: Fine-tune classifier head trên embedding space tốt
    """

    def __init__(self, num_labels=21, hidden_size=256, temperature=0.07):
        super().__init__()

        # Encoder
        self.encoder = AutoModel.from_pretrained("vinai/phobert-base")
        self.projector = nn.Sequential(
            nn.Linear(768, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Classifier (train ở Stage 2)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.temperature = temperature

    def encode(self, input_ids, attention_mask):
        """Encode conversation → normalized embedding"""
        outputs = self.encoder(input_ids, attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        projected = self.projector(cls_emb)

        # L2 normalize
        normalized = nn.functional.normalize(projected, dim=-1)
        return normalized

    def contrastive_loss(self, embeddings, labels_multihot):
        """
        Multi-label Supervised Contrastive Loss

        Args:
            embeddings: [batch, hidden] normalized embeddings
            labels_multihot: [batch, 21] multi-hot labels
        """
        batch_size = embeddings.size(0)

        # Cosine similarity matrix
        sim_matrix = torch.mm(embeddings, embeddings.t()) / self.temperature
        # sim_matrix: [batch, batch]

        # Label similarity matrix (IoU)
        intersection = torch.mm(labels_multihot, labels_multihot.t())
        union = labels_multihot.sum(dim=1, keepdim=True) + \
                labels_multihot.sum(dim=1, keepdim=True).t() - intersection
        label_sim = intersection / (union + 1e-8)
        # label_sim: [batch, batch] giá trị 0-1

        # Mask: loại bỏ diagonal (self-similarity)
        mask = torch.eye(batch_size, device=embeddings.device).bool()
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))

        # Positive weight = label similarity
        pos_weight = label_sim.masked_fill(mask, 0)

        # Loss
        exp_sim = torch.exp(sim_matrix)
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True))

        # Weighted contrastive loss
        loss = -(pos_weight * log_prob).sum(dim=1) / (pos_weight.sum(dim=1) + 1e-8)

        return loss.mean()

    def forward_stage1(self, input_ids, attention_mask, labels):
        """Stage 1: Contrastive learning"""
        embeddings = self.encode(input_ids, attention_mask)
        loss = self.contrastive_loss(embeddings, labels)
        return loss

    def forward_stage2(self, input_ids, attention_mask):
        """Stage 2: Classification"""
        embeddings = self.encode(input_ids, attention_mask)
        logits = self.classifier(embeddings)
        return logits
```

### 10.4 Training Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│  Stage 1: Contrastive Pre-training (50 epochs)                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  for each batch:                                           │  │
│  │    1. Encode tất cả conversations → embeddings             │  │
│  │    2. Tính label similarity matrix (IoU)                   │  │
│  │    3. Tính contrastive loss                                │  │
│  │    4. Backprop → cập nhật encoder + projector              │  │
│  │                                                            │  │
│  │  Kết quả: Embedding space tốt                              │  │
│  │  - Cùng labels → gần nhau                                  │  │
│  │  - Khác labels → xa nhau                                   │  │
│  └────────────────────────────────────────────────────────────┘  │
│                            │                                      │
│                            ▼                                      │
│  Stage 2: Classifier Fine-tuning (20 epochs)                     │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  FREEZE encoder (hoặc low lr)                              │  │
│  │                                                            │  │
│  │  for each batch:                                           │  │
│  │    1. Encode conversations (frozen/slow encoder)           │  │
│  │    2. Classifier head: embedding → 21 labels               │  │
│  │    3. BCE/Focal Loss vs ground truth                       │  │
│  │    4. Backprop → cập nhật classifier (+ fine-tune encoder) │  │
│  │                                                            │  │
│  │  Kết quả: Classifier chính xác trên embedding space tốt   │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

### 10.5 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Embedding space có cấu trúc tốt | ❌ Training 2 stages phức tạp |
| ✅ Robust với small data | ❌ Cần batch size lớn (≥32) |
| ✅ Kết hợp tốt với phương pháp khác | ❌ Sensitive với temperature τ |
| ✅ F1 ~0.82-0.87 | ❌ Multi-label IoU similarity không hoàn hảo |

---

## 11. PHƯƠNG PHÁP 9: MAMBA STATE SPACE MODEL

### 11.1 Tổng quan

Mamba là kiến trúc mới (2024) thay thế Transformer, sử dụng State Space Model (SSM) với **O(n) complexity** thay vì O(n²) của attention.

```
┌─────────────────────────────────────────────────────────────────────┐
│              TRANSFORMER vs MAMBA                                    │
│                                                                      │
│  TRANSFORMER (PhoBERT, GPT):                                        │
│  ┌──────────────────────────────────────────┐                       │
│  │  Self-Attention: Mỗi token chú ý vào    │                       │
│  │  TẤT CẢ các tokens khác                  │                       │
│  │                                           │                       │
│  │  [t1]──┐──┐──┐                            │                       │
│  │  [t2]──┤──┤──┤  Mỗi cặp token có         │                       │
│  │  [t3]──┤──┤──┤  1 attention weight        │                       │
│  │  [t4]──┘──┘──┘                            │                       │
│  │                                           │                       │
│  │  Complexity: O(n²) với n = sequence length│                       │
│  │  → Chậm với conversation dài!             │                       │
│  └──────────────────────────────────────────┘                       │
│                                                                      │
│  MAMBA (State Space Model):                                          │
│  ┌──────────────────────────────────────────┐                       │
│  │  Selective SSM: Mỗi token cập nhật        │                       │
│  │  hidden state một cách selective          │                       │
│  │                                           │                       │
│  │  [t1] → [h1] → [t2] → [h2] → [t3] → ... │                       │
│  │                                           │                       │
│  │  h_t = A · h_{t-1} + B · x_t             │                       │
│  │  y_t = C · h_t                            │                       │
│  │                                           │                       │
│  │  A, B, C là input-dependent (selective!)  │                       │
│  │                                           │                       │
│  │  Complexity: O(n) linear!                 │                       │
│  │  → 5x nhanh hơn cho sequence dài         │                       │
│  └──────────────────────────────────────────┘                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 11.2 Selective State Space mechanism

```
┌─────────────────────────────────────────────────────────────────────┐
│              SELECTIVE SSM CHI TIẾT                                   │
│                                                                      │
│  Input sequence: x = [x_1, x_2, ..., x_n]                          │
│                                                                      │
│  Traditional SSM (fixed parameters):                                 │
│  ┌──────────────────────────────────────────────────┐               │
│  │  h_t = A · h_{t-1} + B · x_t                     │               │
│  │  y_t = C · h_t                                    │               │
│  │  A, B, C là fixed matrices → không selective      │               │
│  └──────────────────────────────────────────────────┘               │
│                                                                      │
│  Mamba Selective SSM (input-dependent):                              │
│  ┌──────────────────────────────────────────────────┐               │
│  │  B_t = Linear_B(x_t)     ← phụ thuộc input       │               │
│  │  C_t = Linear_C(x_t)     ← phụ thuộc input       │               │
│  │  Δ_t = softplus(Linear_Δ(x_t))  ← step size      │               │
│  │                                                    │               │
│  │  Ā_t = exp(Δ_t · A)      ← discretized A          │               │
│  │  B̄_t = Δ_t · B_t          ← discretized B          │               │
│  │                                                    │               │
│  │  h_t = Ā_t · h_{t-1} + B̄_t · x_t                  │               │
│  │  y_t = C_t · h_t                                   │               │
│  └──────────────────────────────────────────────────┘               │
│                                                                      │
│  "Selective" nghĩa là:                                               │
│  - Với token QUAN TRỌNG: Δ_t LỚN → ghi nhớ mạnh vào state         │
│  - Với token KHÔNG QUAN TRỌNG: Δ_t NHỎ → bỏ qua, giữ state cũ     │
│                                                                      │
│  Ví dụ trong dialogue:                                               │
│  "Khách: [mạng chậm] quá, [modem hỏng] rồi, ơ mà thôi..."         │
│           ↑ Δ lớn         ↑ Δ lớn            ↑ Δ nhỏ (noise)        │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 11.3 Code Implementation

```python
# Cần cài: pip install mamba-ssm
from mamba_ssm import Mamba

class MambaDialogueClassifier(nn.Module):
    """
    Mamba SSM cho dialogue classification
    Ưu điểm: O(n) complexity, xử lý conversation dài hiệu quả
    """

    def __init__(
        self,
        num_labels=21,
        d_model=768,
        d_state=16,
        d_conv=4,
        expand=2,
        num_layers=4,
        dropout=0.1
    ):
        super().__init__()

        # ===== TEXT ENCODER =====
        # Dùng PhoBERT tokenizer, nhưng thay Transformer bằng Mamba
        self.embedding = nn.Embedding(64000, d_model)  # PhoBERT vocab

        # Hoặc: Dùng PhoBERT encode → feed vào Mamba
        self.phobert = AutoModel.from_pretrained("vinai/phobert-base")
        self.proj = nn.Linear(768, d_model)

        # ===== MAMBA LAYERS =====
        self.mamba_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        for _ in range(num_layers):
            self.mamba_layers.append(
                Mamba(
                    d_model=d_model,
                    d_state=d_state,    # SSM state dimension
                    d_conv=d_conv,      # Local convolution width
                    expand=expand       # Block expansion factor
                )
            )
            self.layer_norms.append(nn.LayerNorm(d_model))

        # ===== POOLING + CLASSIFIER =====
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_labels)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        """
        Forward pass

        PhoBERT encode → Mamba layers → Pooling → Classifier
        """
        # 1. PhoBERT encoding (hoặc embedding lookup)
        with torch.no_grad():
            bert_out = self.phobert(input_ids, attention_mask)
        x = self.proj(bert_out.last_hidden_state)
        # x: [batch, seq_len, d_model]

        # 2. Mamba layers (residual connections)
        for mamba, norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = norm(x)
            x = mamba(x)       # Selective SSM
            x = x + residual   # Residual connection
        # x: [batch, seq_len, d_model]

        # 3. Pooling
        x = x.transpose(1, 2)  # [batch, d_model, seq_len]
        x = self.pool(x).squeeze(-1)  # [batch, d_model]

        # 4. Classification
        logits = self.classifier(x)
        probs = self.sigmoid(logits)

        return logits, probs
```

### 11.4 Khi nào dùng Mamba?

```
✅ TỐT KHI:
- Conversation rất dài (>512 tokens) → O(n) thay vì O(n²)
- Cần inference nhanh (real-time)
- GPU memory hạn chế
- Cần xử lý streaming input

❌ KHÔNG CẦN THIẾT KHI:
- Conversation ngắn (<256 tokens) → Transformer đã đủ nhanh
- Cần attention visualization (Mamba không có attention weights)
- Pre-trained models đã đủ tốt (PhoBERT đã train sẵn cho Vietnamese)
```

### 11.5 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ O(n) complexity, nhanh gấp 5x | ❌ Chưa có pre-trained cho Vietnamese |
| ✅ Xử lý sequence dài tốt | ❌ Ít mature hơn Transformer |
| ✅ Memory efficient | ❌ Không có attention visualization |
| ✅ F1 ~0.80-0.85 (kỳ vọng) | ❌ Cần train from scratch hoặc hybrid |

---

## 12. PHƯƠNG PHÁP 10: MIXTURE OF EXPERTS (MoE)

### 12.1 Tổng quan

MoE sử dụng nhiều "expert" networks chuyên biệt, một router sẽ chọn expert phù hợp nhất cho mỗi input.

```
┌─────────────────────────────────────────────────────────────────────┐
│              MIXTURE OF EXPERTS CONCEPT                               │
│                                                                      │
│  Ý tưởng: Thay vì 1 model giải quyết mọi thứ,                     │
│  dùng nhiều "chuyên gia" (experts), mỗi expert giỏi 1 nhóm topics  │
│                                                                      │
│  Expert 1: Giỏi về Dịch vụ (Tư vấn, Đăng ký, Gia hạn, ...)       │
│  Expert 2: Giỏi về Kỹ thuật (CLDV, CLM, Báo hỏng, ...)            │
│  Expert 3: Giỏi về Tài chính (Cước, Hóa đơn, Khuyến mại, ...)     │
│  Expert 4: Giỏi về Hợp đồng (Thanh lý, Chuyển nhượng, Hủy, ...)   │
│                                                                      │
│                         INPUT                                        │
│                          │                                           │
│                          ▼                                           │
│                    ┌───────────┐                                     │
│                    │  ROUTER   │                                     │
│                    │ (Gating)  │                                     │
│                    └─────┬─────┘                                     │
│                          │                                           │
│              ┌───────────┼───────────┐                               │
│              │           │           │                               │
│     w1=0.6  ▼   w2=0.3  ▼   w3=0.1  ▼   w4=0.0                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐               │
│  │ Expert 1 │ │ Expert 2 │ │ Expert 3 │ │ Expert 4 │               │
│  │ (Dịch vụ)│ │ (Kỹ thuật)│ │ (Tài chính)│ │(Hợp đồng)│               │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └──────────┘               │
│       │            │            │                                    │
│       ▼            ▼            ▼                                    │
│  ┌──────────────────────────────────────┐                           │
│  │  Output = 0.6·E1 + 0.3·E2 + 0.1·E3  │                           │
│  │  (Weighted combination)               │                           │
│  └──────────────────────────────────────┘                           │
│                          │                                           │
│                          ▼                                           │
│                   [21 label probs]                                   │
│                                                                      │
│  Ví dụ: "Mạng chậm, cước cao"                                       │
│  → Router chọn Expert 2 (Kỹ thuật) + Expert 3 (Tài chính)          │
│  → Expert 4 (Hợp đồng) không cần activate (w4=0)                   │
│  → SPARSE activation → tiết kiệm compute                           │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 12.2 Sparse Gating (Top-K Router)

```
┌─────────────────────────────────────────────────────────────────────┐
│              TOP-K GATING MECHANISM                                   │
│                                                                      │
│  Input embedding: x ∈ R^hidden                                       │
│                                                                      │
│  Step 1: Router scores                                               │
│  ┌──────────────────────────────────────┐                           │
│  │  g = W_gate · x + noise             │                           │
│  │  g ∈ R^num_experts                   │                           │
│  │                                       │                           │
│  │  g = [2.1, 3.5, 0.8, -0.2]          │                           │
│  │       E1    E2   E3    E4             │                           │
│  └──────────────────────────────────────┘                           │
│                                                                      │
│  Step 2: Top-K selection (K=2)                                      │
│  ┌──────────────────────────────────────┐                           │
│  │  Keep top-2, mask rest to -inf       │                           │
│  │  g = [-inf, 3.5, 0.8, -inf]         │                           │
│  │              E2   E3                  │                           │
│  └──────────────────────────────────────┘                           │
│                                                                      │
│  Step 3: Softmax → weights                                          │
│  ┌──────────────────────────────────────┐                           │
│  │  w = softmax(g)                       │                           │
│  │  w = [0, 0.94, 0.06, 0]             │                           │
│  │          E2=94%  E3=6%               │                           │
│  │                                       │                           │
│  │  → Chỉ 2/4 experts được activate!   │                           │
│  │  → Tiết kiệm 50% compute            │                           │
│  └──────────────────────────────────────┘                           │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 12.3 Code Implementation

```python
class TopKRouter(nn.Module):
    """
    Top-K Gating Router
    Chọn K experts tốt nhất cho mỗi input
    """

    def __init__(self, input_dim, num_experts, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x):
        """
        Args:
            x: [batch, hidden]
        Returns:
            weights: [batch, num_experts] sparse weights
            indices: [batch, top_k] selected expert indices
        """
        # Gate scores
        logits = self.gate(x)  # [batch, num_experts]

        # Top-K selection
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)

        # Create sparse weights
        weights = torch.zeros_like(logits).fill_(float('-inf'))
        weights.scatter_(1, top_k_indices, top_k_logits)
        weights = torch.softmax(weights, dim=-1)

        return weights, top_k_indices


class MoEDialogueClassifier(nn.Module):
    """
    Mixture of Experts cho multi-label dialogue classification

    Mỗi expert chuyên về một nhóm topics
    """

    def __init__(
        self,
        num_labels=21,
        hidden_size=768,
        num_experts=4,
        top_k=2,
        expert_hidden=256,
        dropout=0.1
    ):
        super().__init__()

        # Shared encoder
        self.encoder = AutoModel.from_pretrained("vinai/phobert-base")

        # Router
        self.router = TopKRouter(hidden_size, num_experts, top_k)

        # Experts (mỗi expert là một FFN)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, expert_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(expert_hidden, num_labels)
            )
            for _ in range(num_experts)
        ])

        # Load balancing loss weight
        self.lb_weight = 0.01

        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        """Forward pass với MoE"""

        # 1. Encode
        outputs = self.encoder(input_ids, attention_mask)
        x = outputs.last_hidden_state[:, 0, :]  # [batch, 768]

        # 2. Route
        weights, indices = self.router(x)
        # weights: [batch, num_experts]
        # indices: [batch, top_k]

        # 3. Expert computation
        expert_outputs = torch.stack([
            expert(x) for expert in self.experts
        ], dim=1)
        # expert_outputs: [batch, num_experts, num_labels]

        # 4. Weighted combination
        logits = torch.sum(
            weights.unsqueeze(-1) * expert_outputs,
            dim=1
        )
        # logits: [batch, num_labels]

        probs = self.sigmoid(logits)

        # 5. Load balancing loss
        # Đảm bảo mọi expert được sử dụng đều
        lb_loss = self._load_balancing_loss(weights)

        return logits, probs, lb_loss

    def _load_balancing_loss(self, weights):
        """
        Load Balancing Loss: Phạt khi 1 expert bị dùng quá nhiều
        Đảm bảo experts được sử dụng đồng đều
        """
        # Trung bình usage của mỗi expert
        avg_usage = weights.mean(dim=0)  # [num_experts]

        # Ideal: mỗi expert dùng 1/num_experts
        ideal = 1.0 / weights.size(1)

        # Variance penalty
        lb_loss = ((avg_usage - ideal) ** 2).sum()

        return lb_loss * self.lb_weight
```

### 12.4 Expert Specialization

```
┌─────────────────────────────────────────────────────────────────────┐
│              EXPERT SPECIALIZATION (SAU TRAINING)                    │
│                                                                      │
│  Expert 0 (Dịch vụ cơ bản):                                        │
│  ┌────────────────────────────────────────────────┐                 │
│  │  Specializes in: Tư vấn, Đăng ký, Gia hạn,    │                 │
│  │  Bổ sung, Thay đổi, Khuyến mại, Nâng cấp      │                 │
│  │  Activated by: "đăng ký", "gói cước", "ưu đãi" │                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
│  Expert 1 (Vấn đề kỹ thuật):                                       │
│  ┌────────────────────────────────────────────────┐                 │
│  │  Specializes in: CLDV, CLM, Báo hỏng           │                 │
│  │  Activated by: "chậm", "lag", "hỏng", "mất sóng"│                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
│  Expert 2 (Tài chính):                                              │
│  ┌────────────────────────────────────────────────┐                 │
│  │  Specializes in: Cước, Hóa đơn                  │                 │
│  │  Activated by: "cước", "tiền", "hóa đơn", "phí" │                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
│  Expert 3 (Hợp đồng):                                              │
│  ┌────────────────────────────────────────────────┐                 │
│  │  Specializes in: Thanh lý, Chuyển nhượng, Hủy,  │                 │
│  │  Di chuyển, Tạm dừng, Khôi phục, Chuyển đổi    │                 │
│  │  Activated by: "hủy", "thanh lý", "chuyển"      │                 │
│  └────────────────────────────────────────────────┘                 │
│                                                                      │
│  → Model TỰ HỌC specialization qua training!                       │
│  → Không cần hard-code expert-topic mapping                         │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 12.5 Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Sparse activation → tiết kiệm compute | ❌ Load balancing khó tune |
| ✅ Mỗi expert chuyên biệt hóa | ❌ Cần đủ data để mỗi expert có data |
| ✅ Scale tốt (thêm experts) | ❌ Phức tạp implementation |
| ✅ F1 ~0.83-0.88 | ❌ Với 200 samples, 4 experts có thể overfit |

---

## 12.7 CÁC PHƯƠNG PHÁP MỚI PHÙ HỢP HƠN (2024-2025)

> Sau khi phân tích nhược điểm của 10 phương pháp trên, phần này trình bày **5 phương pháp mới** từ nghiên cứu 2024-2025, được đánh giá **phù hợp hơn** với đặc thù bài toán VNPT:
> - 1000 samples (small-medium data)
> - 21 labels tiếng Việt
> - Multi-turn dialogue
> - Yêu cầu chất lượng cao nhất

---

### PHƯƠNG PHÁP 11: SetFit (Sentence Transformer Fine-Tuning)

#### Tổng quan

SetFit là framework few-shot của Hugging Face, fine-tune Sentence Transformer chỉ với **8-16 samples/class**, đạt kết quả ngang fine-tune RoBERTa trên **toàn bộ dataset**.

Ref: [SetFit - Hugging Face](https://huggingface.co/blog/setfit)

#### Tại sao phù hợp với bài toán VNPT?

```
┌──────────────────────────────────────────────────────────────────────────┐
│  ĐẶC ĐIỂM BÀI TOÁN               SetFit GIẢI QUYẾT NHƯ THẾ NÀO       │
│                                                                          │
│  1000 samples / 21 labels          SetFit chỉ cần 8-16 samples/class   │
│  = ~47 samples/label               = 1000 samples là DƯ SỨC            │
│                                                                          │
│  Tiếng Việt                        Dùng multilingual Sentence            │
│                                    Transformer (đã hỗ trợ Vietnamese)   │
│                                                                          │
│  Multi-label                       SetFit hỗ trợ native multi-label    │
│                                    qua ClassifierChain/OneVsRest        │
│                                                                          │
│  Không cần prompt engineering      SetFit KHÔNG cần prompts hay          │
│                                    verbalizers (khác GPT/T0)            │
│                                                                          │
│  Training nhanh                    30 giây trên V100, cost $0.025      │
│                                    (rẻ hơn 28x so với T-Few 3B)        │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Cách hoạt động chi tiết

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    SetFit 2-STAGE TRAINING                               │
│                                                                          │
│  ═══ STAGE 1: CONTRASTIVE FINE-TUNING ═══                               │
│                                                                          │
│  Từ 1000 labeled conversations, tạo pairs:                              │
│                                                                          │
│  Positive pair (cùng label set):                                        │
│  ┌─────────────────────────┐  ┌─────────────────────────┐              │
│  │ Conv A: "mạng chậm..."  │──│ Conv B: "internet lag..."│              │
│  │ Labels: [14, 16]        │  │ Labels: [14, 16]        │              │
│  └─────────────────────────┘  └─────────────────────────┘              │
│  → Kéo embedding gần nhau                                              │
│                                                                          │
│  Negative pair (khác label):                                            │
│  ┌─────────────────────────┐  ┌─────────────────────────┐              │
│  │ Conv A: "mạng chậm..."  │──│ Conv C: "đăng ký gói..." │              │
│  │ Labels: [14, 16]        │  │ Labels: [2]             │              │
│  └─────────────────────────┘  └─────────────────────────┘              │
│  → Đẩy embedding ra xa                                                  │
│                                                                          │
│  Sentence Transformer fine-tune trên pairs này                          │
│  → Embedding space: cùng topic cluster = gần, khác topic = xa          │
│                                                                          │
│  ═══ STAGE 2: CLASSIFIER HEAD TRAINING ═══                              │
│                                                                          │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Fine-tuned Sentence Transformer                      │               │
│  │  Conv → embedding 768d (đã có cấu trúc tốt)         │               │
│  └──────────────────────────────┬───────────────────────┘               │
│                                 │                                        │
│                                 ▼                                        │
│  ┌──────────────────────────────────────────────────────┐               │
│  │  Classifier Head (sklearn):                           │               │
│  │  - OneVsRestClassifier(LogisticRegression)            │               │
│  │  - hoặc ClassifierChain(LogisticRegression)           │               │
│  │  Train trên embeddings + labels                       │               │
│  └──────────────────────────────────────────────────────┘               │
│                                 │                                        │
│                                 ▼                                        │
│                          [21 label predictions]                          │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Code Implementation

```python
from setfit import SetFitModel, Trainer, TrainingArguments
from setfit import sample_dataset
from datasets import Dataset

class SetFitDialogueClassifier:
    """
    SetFit cho multi-label dialogue classification
    Ưu điểm: Few-shot, không cần prompt, train cực nhanh
    """

    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        # Multilingual model → hỗ trợ tiếng Việt
        self.model = SetFitModel.from_pretrained(
            model_name,
            multi_target_strategy="one-vs-rest",  # Multi-label
            labels=[
                "Tư vấn", "Đăng ký", "Gia hạn", "Bổ sung", "Thay đổi",
                "Di chuyển", "Tạm dừng", "Khôi phục", "Thanh lý", "Chuyển đổi",
                "Chuyển nhượng", "Hủy", "Khác", "CLDV", "CLM", "Cước",
                "Hóa đơn", "CLPV", "Báo hỏng", "Khuyến mại", "Nâng cấp"
            ]
        )

    def prepare_data(self, conversations_data):
        """Chuyển data sang format SetFit"""
        texts = []
        labels = []

        for item in conversations_data:
            texts.append(item['conversation'])
            labels.append(item['multi_hot'])  # [0,0,1,0,...,1,0]

        return Dataset.from_dict({
            "text": texts,
            "label": labels
        })

    def train(self, train_dataset, val_dataset=None):
        """Train SetFit model"""
        args = TrainingArguments(
            batch_size=16,
            num_epochs=1,           # Contrastive stage
            num_iterations=20,      # Pairs per class
            body_learning_rate=1e-5,
            head_learning_rate=1e-2,
        )

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )

        trainer.train()

    def predict(self, conversation: str) -> list:
        """Predict multi-label"""
        preds = self.model.predict([conversation])
        return preds[0]  # multi-hot vector
```

#### So sánh SetFit vs PhoBERT Baseline

```
┌─────────────────────────────────────────────────────────────────┐
│                PhoBERT Baseline          SetFit                  │
│  Training       ~30 phút GPU            ~30 giây GPU            │
│  Data cần       200+ samples            8-16 per class đủ       │
│  Prompt         Không cần               Không cần               │
│  Multi-label    Tự implement            Native support          │
│  Vietnamese     PhoBERT (mono)          Multilingual ST         │
│  F1 (1000 spl)  0.78-0.83               0.83-0.88 (kỳ vọng)    │
│  Inference      ~50ms                   ~50ms                   │
│  VRAM           4GB                     2GB                     │
└─────────────────────────────────────────────────────────────────┘
```

#### Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Train cực nhanh (30 giây) | ❌ Không có dialogue structure awareness |
| ✅ Few-shot native (8 samples/class đủ) | ❌ Multilingual model yếu hơn mono Vietnamese |
| ✅ Multi-label native | ❌ Classifier head đơn giản (Logistic Regression) |
| ✅ Không cần prompt engineering | ❌ Contrastive pairs cho multi-label phức tạp |
| ✅ Nhẹ, VRAM 2GB | ❌ Không interpretable (không có attention) |

---

### PHƯƠNG PHÁP 12: LAHA - Label Attention + Historical Attention

#### Tổng quan

LAHA (2024, Knowledge-Based Systems) giải quyết đúng 3 vấn đề lớn nhất của multi-label classification mà các phương pháp trước mắc phải.

Ref: [LAHA - ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0950705124005124)

#### 3 Vấn đề LAHA giải quyết

```
┌──────────────────────────────────────────────────────────────────────────┐
│  VẤN ĐỀ 1: NOISE WORDS (PhoBERT Baseline mắc phải)                    │
│  ┌────────────────────────────────────────────────────────────────┐     │
│  │  "Dạ vâng ạ cho em xin số thuê bao, mạng nhà em chậm quá"    │     │
│  │   ↑ noise ↑    ↑ noise ↑              ↑ signal ↑              │     │
│  │                                                                │     │
│  │  PhoBERT: dùng TẤT CẢ words → noise pha loãng signal         │     │
│  │  LAHA: Word Filter lọc chỉ giữ words liên quan tới labels    │     │
│  │        cosine_sim("chậm", "CLDV") = 0.85 → GIỮ              │     │
│  │        cosine_sim("vâng", "CLDV") = 0.12 → BỎ               │     │
│  └────────────────────────────────────────────────────────────────┘     │
│                                                                          │
│  VẤN ĐỀ 2: KHÔNG CÓ FINE-GRAINED MATCHING (CrossAttention mắc phải)  │
│  ┌────────────────────────────────────────────────────────────────┐     │
│  │  CrossAttention: 1 topic embedding represent toàn bộ topic    │     │
│  │  → Không biết TỪ NÀO match với label nào                     │     │
│  │                                                                │     │
│  │  LAHA: Co-Attention giữa words VÀ labels                      │     │
│  │  → Biết chính xác "chậm" match "CLDV", "cước" match "Cước"  │     │
│  │  → Adaptive fusion kết hợp 2 chiều attention                  │     │
│  └────────────────────────────────────────────────────────────────┘     │
│                                                                          │
│  VẤN ĐỀ 3: DATA IMBALANCE + ERROR ACCUMULATION                        │
│  ┌────────────────────────────────────────────────────────────────┐     │
│  │  Labels hiếm (Chuyển nhượng: 5 samples) bị overfit            │     │
│  │  Epoch 1: predict đúng 3/5 → small error                     │     │
│  │  Epoch 10: error tích lũy → predict sai 4/5                  │     │
│  │                                                                │     │
│  │  LAHA: Historical Attention theo dõi predictions QUA EPOCHS   │     │
│  │  → Nếu epoch trước predict đúng label X → tăng confidence    │     │
│  │  → Nếu epoch trước predict sai label X → giảm, cẩn thận hơn │     │
│  │  → Tránh error accumulation qua các epoch                     │     │
│  └────────────────────────────────────────────────────────────────┘     │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Kiến trúc chi tiết

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        LAHA ARCHITECTURE                                 │
│                                                                          │
│  INPUT: Conversation text                                                │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────────────────────────────────┐                               │
│  │  BERT/PhoBERT ENCODER                │                               │
│  │  → word embeddings: [seq_len, 768]   │                               │
│  │  → label embeddings: [21, 768]       │                               │
│  └──────────────────┬───────────────────┘                               │
│                     │                                                    │
│       ┌─────────────┴─────────────┐                                     │
│       ▼                           ▼                                     │
│  ┌──────────┐               ┌──────────┐                                │
│  │  Words   │               │  Labels  │                                │
│  │  W∈R^nxd │               │  L∈R^21xd│                                │
│  └────┬─────┘               └────┬─────┘                                │
│       │                          │                                      │
│       ▼                          │                                      │
│  ┌──────────────────┐            │                                      │
│  │  WORD FILTER     │            │                                      │
│  │  sim(w_i, l_j)   │◄───────────┘                                      │
│  │  Keep if sim>θ   │                                                   │
│  │  → W' (filtered) │                                                   │
│  └────┬─────────────┘                                                   │
│       │                                                                  │
│       ├──────────────────────────┐                                      │
│       ▼                          ▼                                      │
│  ┌──────────────┐          ┌──────────────┐                             │
│  │     DSA      │          │      LA      │                             │
│  │  (Document   │          │   (Label     │                             │
│  │   Self-Attn) │          │   Attention) │                             │
│  └──────┬───────┘          └──────┬───────┘                             │
│         │                         │                                      │
│         ▼                         ▼                                      │
│  ┌──────────────┐          ┌──────────────┐                             │
│  │   DSA-co     │◄────────►│    LA-co     │                             │
│  │ (DSA-attended│          │ (LA-attended │                             │
│  │  by LA)      │          │  by DSA)     │                             │
│  └──────┬───────┘          └──────┬───────┘                             │
│         │                         │                                      │
│         └───────────┬─────────────┘                                     │
│                     ▼                                                    │
│            ┌────────────────┐                                           │
│            │ ADAPTIVE FUSION│                                           │
│            │ α·DSA-co +     │                                           │
│            │ (1-α)·LA-co   │                                           │
│            └───────┬────────┘                                           │
│                    │                                                     │
│                    ▼                                                     │
│            ┌────────────────────┐                                       │
│            │ HISTORICAL ATTN    │                                       │
│            │ Theo dõi prediction│                                       │
│            │ qua các epochs     │                                       │
│            │ → smooth errors    │                                       │
│            └───────┬────────────┘                                       │
│                    │                                                     │
│                    ▼                                                     │
│            [21 label probabilities]                                      │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Word filter loại bỏ noise hiệu quả | ❌ Chưa có speaker awareness |
| ✅ Fine-grained word-label matching | ❌ Historical attention thêm complexity |
| ✅ Historical attention chống overfit labels hiếm | ❌ Cần tune threshold cho word filter |
| ✅ SOTA trên 4 benchmarks (2024) | ❌ Chưa test trên dialogue data |
| ✅ F1 kỳ vọng: 0.85-0.90 (với 1000 samples) | ❌ Cần adapt cho multi-turn format |

---

### PHƯƠNG PHÁP 13: ViDeBERTa + Focal Loss (Vietnamese DeBERTa)

#### Tổng quan

ViDeBERTa (2023, EACL Findings) là pre-trained model cho tiếng Việt dựa trên kiến trúc DeBERTa, đạt SOTA trên nhiều Vietnamese NLU tasks với **ít parameters hơn PhoBERT**.

Ref: [ViDeBERTa - ACL Anthology](https://aclanthology.org/2023.findings-eacl.79/)

#### Tại sao tốt hơn PhoBERT?

```
┌──────────────────────────────────────────────────────────────────────────┐
│              ViDeBERTa vs PhoBERT                                        │
│                                                                          │
│  ┌─────────────────┬──────────────────┬──────────────────┐              │
│  │                 │ PhoBERT-large    │ ViDeBERTa-base   │              │
│  ├─────────────────┼──────────────────┼──────────────────┤              │
│  │ Parameters      │ 370M             │ 86M (23%!)       │              │
│  │ Architecture    │ RoBERTa          │ DeBERTa          │              │
│  │ NER F1          │ 93.6             │ 93.8 ✅ tốt hơn  │              │
│  │ POS tagging     │ 96.7             │ 96.8 ✅ tốt hơn  │              │
│  │ QA F1           │ 80.9             │ 82.1 ✅ tốt hơn  │              │
│  │ VRAM            │ ~6GB             │ ~2GB ✅ nhẹ hơn   │              │
│  │ Inference       │ ~80ms            │ ~30ms ✅ nhanh hơn│              │
│  └─────────────────┴──────────────────┴──────────────────┘              │
│                                                                          │
│  DeBERTa có gì hơn RoBERTa?                                            │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  1. Disentangled Attention:                                 │         │
│  │     Tách CONTENT attention và POSITION attention             │         │
│  │     → "mạng chậm" ở vị trí nào cũng nhận diện tốt         │         │
│  │     → RoBERTa trộn content+position → position bias        │         │
│  │                                                              │         │
│  │  2. Enhanced Mask Decoder:                                   │         │
│  │     Thêm absolute position vào cuối (sau tất cả layers)    │         │
│  │     → Hiểu thứ tự từ tốt hơn                                │         │
│  │     → Quan trọng cho dialogue: thứ tự turns có ý nghĩa     │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
│  → ViDeBERTa-base (86M) ≥ PhoBERT-large (370M) trên Vietnamese tasks  │
│  → NHẸ HƠN 4x, NHANH HƠN 2.5x, TỐT BẰNG HOẶC HƠN                  │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Kiến trúc cho bài toán

```
┌──────────────────────────────────────────────────────────────────────────┐
│                                                                          │
│  INPUT: "[1]Khách: mạng chậm [SEP] [2]Bot: Vâng ạ [SEP] ..."          │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────────────────────────────────────┐                           │
│  │  ViDeBERTa-base (86M params)             │                           │
│  │  - Disentangled Attention                 │                           │
│  │  - Enhanced Mask Decoder                  │                           │
│  │  Output: [batch, seq_len, 768]           │                           │
│  └──────────────────┬───────────────────────┘                           │
│                     │                                                    │
│                     ▼                                                    │
│  ┌──────────────────────────────────────────┐                           │
│  │  MEAN POOLING (tốt hơn [CLS] cho DeBERTa)│                          │
│  │  → [batch, 768]                           │                           │
│  └──────────────────┬───────────────────────┘                           │
│                     │                                                    │
│                     ▼                                                    │
│  ┌──────────────────────────────────────────┐                           │
│  │  Classification Head                      │                           │
│  │  Linear(768→256) → ReLU → Dropout(0.2)  │                           │
│  │  Linear(256→21) → Sigmoid                 │                           │
│  └──────────────────┬───────────────────────┘                           │
│                     │                                                    │
│                     ▼                                                    │
│  ┌──────────────────────────────────────────┐                           │
│  │  FOCAL LOSS (γ=2, α=0.25)               │                           │
│  │  → Giảm weight easy examples             │                           │
│  │  → Tập trung vào hard/rare labels        │                           │
│  └──────────────────────────────────────────┘                           │
│                                                                          │
│  F1 kỳ vọng: 0.82-0.87 (với 1000 samples)                              │
│  VRAM: ~2GB | Inference: ~30ms | Train: ~15 phút                       │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ SOTA Vietnamese với 23% params của PhoBERT-large | ❌ Vẫn là flat encoder (không hiểu dialogue structure) |
| ✅ Disentangled attention → position invariant | ❌ Giới hạn 512 tokens |
| ✅ Nhẹ (86M), nhanh, VRAM thấp | ❌ Chưa phổ biến bằng PhoBERT (ít community) |
| ✅ Drop-in replacement cho PhoBERT | ❌ Cần test thêm trên dialogue tasks |

---

### PHƯƠNG PHÁP 14: Coarse-to-Fine Prototype Learning (CFPL)

#### Tổng quan

CFPL (EMNLP 2024 Findings) là phương pháp prototype-based dành riêng cho **multi-label few-shot intent detection trong dialogue**.

Ref: [CFPL - ACL Anthology](https://aclanthology.org/2024.findings-emnlp.140/)

#### Tại sao phù hợp nhất cho bài toán VNPT?

```
┌──────────────────────────────────────────────────────────────────────────┐
│  CFPL được THIẾT KẾ ĐÚNG cho bài toán này:                             │
│                                                                          │
│  ✅ Multi-label    → CFPL xử lý multi-label NATIVE                     │
│  ✅ Few-shot       → 1000 samples / 21 classes = few-shot setting       │
│  ✅ Dialogue       → Tested trên StanfordLU, CrossWOZ (dialogue data)  │
│  ✅ Intent detect  → Topic classification ≈ intent detection            │
│                                                                          │
│  Không phương pháp nào trong 10 phương pháp trước được                  │
│  thiết kế ĐÚNG CHO CẢ 4 đặc điểm trên cùng lúc!                       │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Cách hoạt động

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    CFPL: COARSE-TO-FINE PROTOTYPE LEARNING              │
│                                                                          │
│  ═══ PHASE 1: LABEL SYNSET AUGMENTATION ═══                            │
│                                                                          │
│  Vấn đề: Label "CLDV" quá ngắn, model khó hiểu                        │
│  Giải pháp: Mở rộng label bằng từ đồng nghĩa / mô tả                  │
│                                                                          │
│  "CLDV" → augmented labels:                                              │
│  ┌──────────────────────────────────────────────┐                       │
│  │  "chất lượng dịch vụ"                         │                       │
│  │  "internet chậm"                               │                       │
│  │  "mất mạng"                                    │                       │
│  │  "wifi yếu"                                    │                       │
│  │  "lag giật"                                    │                       │
│  └──────────────────────────────────────────────┘                       │
│  → Concatenate với support examples → richer embeddings                 │
│                                                                          │
│  ═══ PHASE 2: COARSE PROTOTYPE (Instance-level) ═══                    │
│                                                                          │
│  Cho mỗi class, tính "prototype" = trung bình embeddings              │
│  của tất cả support examples thuộc class đó                             │
│                                                                          │
│  Class "CLDV" prototype:                                                │
│  ┌──────────────────────────────────────────────┐                       │
│  │  p_CLDV = mean(                               │                       │
│  │    embed("mạng chậm quá"),                    │                       │
│  │    embed("internet lag liên tục"),             │                       │
│  │    embed("wifi không vào được"),               │                       │
│  │    ...                                         │                       │
│  │  )                                             │                       │
│  └──────────────────────────────────────────────┘                       │
│                                                                          │
│  ═══ PHASE 3: FINE PROTOTYPE (Cross-attention refinement) ═══          │
│                                                                          │
│  ┌────────────────────────────────────────────────────────┐             │
│  │  Self-Attention: Intra-domain                          │             │
│  │  Các support examples trong cùng class attend nhau    │             │
│  │  → Tìm common patterns (features chung của CLDV)     │             │
│  │                                                        │             │
│  │  Cross-Attention: Query ↔ Support                      │             │
│  │  Query conversation attend tới support examples        │             │
│  │  → Tìm phần nào của query GIỐNG support               │             │
│  │  → Refine prototype cho specific query                │             │
│  └────────────────────────────────────────────────────────┘             │
│                                                                          │
│  ═══ PHASE 4: MULTI-LABEL PREDICTION ═══                               │
│                                                                          │
│  ┌────────────────────────────────────────────────────────┐             │
│  │  Tính distance(query, prototype_i) cho mỗi class i    │             │
│  │                                                        │             │
│  │  query = embed("mạng chậm, cước cao, modem hỏng")    │             │
│  │                                                        │             │
│  │  dist(query, p_CLDV)    = 0.15 → gần → label ✅       │             │
│  │  dist(query, p_Đăng_ký) = 0.82 → xa  → no label      │             │
│  │  dist(query, p_Cước)    = 0.21 → gần → label ✅       │             │
│  │  dist(query, p_Báo_hỏng)= 0.18 → gần → label ✅      │             │
│  │  ...                                                   │             │
│  │                                                        │             │
│  │  Multi-label: chọn TẤT CẢ classes có dist < threshold │             │
│  └────────────────────────────────────────────────────────┘             │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Thiết kế đúng cho multi-label few-shot dialogue | ❌ Cần episodic training (phức tạp) |
| ✅ Label augmentation giải quyết label ngắn/mơ hồ | ❌ Chưa có pre-trained Vietnamese version |
| ✅ Cross-attention refine prototype per query | ❌ Performance phụ thuộc label synset quality |
| ✅ Tested trên dialogue benchmarks (EMNLP 2024) | ❌ Cần adapt WordNet → Vietnamese synonyms |
| ✅ F1 kỳ vọng: 0.85-0.90 | ❌ Inference chậm hơn flat classifier |

---

### PHƯƠNG PHÁP 15: LLM-as-Judge Multi-Criteria Decomposition

#### Tổng quan

Thay vì yêu cầu LLM predict tất cả 21 labels cùng lúc (dễ hallucinate), **phân tách thành 21 câu hỏi Yes/No độc lập**, mỗi câu LLM chỉ cần trả lời 1 label.

Ref: [Chae & Davidson 2025 - SAGE](https://journals.sagepub.com/doi/10.1177/00491241251325243)

#### Tại sao khắc phục nhược điểm của QLoRA LLM?

```
┌──────────────────────────────────────────────────────────────────────────┐
│  QLoRA LLM (cũ):                                                        │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  Prompt: "Phân loại conversation này vào 21 topics"        │         │
│  │  LLM phải output: "[14, 16, 19]"                           │         │
│  │                                                              │         │
│  │  Vấn đề:                                                    │         │
│  │  - Hallucinate thêm label thừa                              │         │
│  │  - Format output không ổn định                              │         │
│  │  - Khó calibrate confidence                                 │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
│  LLM-as-Judge Decomposed (mới):                                        │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  21 câu hỏi YES/NO ĐỘC LẬP:                               │         │
│  │                                                              │         │
│  │  Q1: "Khách hàng có hỏi tư vấn thông tin không?"           │         │
│  │  → LLM: "Không" (confidence: 0.95)                          │         │
│  │                                                              │         │
│  │  Q14: "Khách hàng có phản ánh chất lượng dịch vụ không?"   │         │
│  │  → LLM: "Có, vì khách nói mạng chậm" (confidence: 0.92)   │         │
│  │                                                              │         │
│  │  Q16: "Khách hàng có thắc mắc về cước phí không?"          │         │
│  │  → LLM: "Có, vì khách hỏi cước 300k" (confidence: 0.88)   │         │
│  │                                                              │         │
│  │  ...21 câu hỏi...                                           │         │
│  │                                                              │         │
│  │  Ưu điểm:                                                   │         │
│  │  ✅ Mỗi câu hỏi ĐƠN GIẢN → LLM answer chính xác hơn      │         │
│  │  ✅ Format Yes/No → KHÔNG BAO GIỜ parse error               │         │
│  │  ✅ Có confidence per label → threshold optimization        │         │
│  │  ✅ Giảm hallucination (chỉ hỏi 1 label/lần)              │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Kiến trúc chi tiết

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    LLM-as-JUDGE DECOMPOSED                               │
│                                                                          │
│  INPUT: Conversation                                                     │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  DECOMPOSER: Tạo 21 prompts, mỗi prompt cho 1 label        │       │
│  │                                                              │       │
│  │  Template:                                                   │       │
│  │  "Đọc hội thoại sau:                                        │       │
│  │   {conversation}                                             │       │
│  │                                                              │       │
│  │   Câu hỏi: Trong hội thoại trên, khách hàng có ĐỀ CẬP     │       │
│  │   vấn đề về {topic_description} không?                       │       │
│  │                                                              │       │
│  │   Chỉ xét những gì KHÁCH HÀNG nói (không xét Bot/TVV).     │       │
│  │   Trả lời: Có hoặc Không. Giải thích ngắn gọn."            │       │
│  └──────────────────────────┬───────────────────────────────────┘       │
│                              │                                           │
│              ┌───────────────┼───────────────┐                          │
│              ▼               ▼               ▼                          │
│  ┌────────────────┐ ┌────────────────┐ ┌────────────────┐              │
│  │  LLM Judge #1  │ │  LLM Judge #14 │ │  LLM Judge #21 │              │
│  │  Topic: Tư vấn │ │  Topic: CLDV   │ │  Topic: Nâng cấp│              │
│  │                 │ │                 │ │                 │              │
│  │  Answer: Không  │ │  Answer: Có    │ │  Answer: Không  │              │
│  │  Conf: 0.95     │ │  Conf: 0.92    │ │  Conf: 0.88     │              │
│  └────────┬────────┘ └────────┬────────┘ └────────┬────────┘              │
│           │                   │                   │                      │
│           └───────────────────┼───────────────────┘                      │
│                               ▼                                          │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │  AGGREGATOR:                                                  │       │
│  │  Collect 21 answers → multi-hot vector                        │       │
│  │  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0] │
│  │                                             ↑     ↑           │       │
│  │                                           CLDV   Cước         │       │
│  └──────────────────────────────────────────────────────────────┘       │
│                                                                          │
│  TỐI ƯU: Batch 21 câu hỏi thành 1 prompt với structured output        │
│  → Giảm từ 21 API calls xuống 1-3 API calls                            │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Prompt tối ưu (batched)

```python
BATCHED_PROMPT = """
Đọc hội thoại sau và trả lời 21 câu hỏi Yes/No.
CHỈ XÉT những gì KHÁCH HÀNG nói. KHÔNG xét Bot hoặc Tư vấn viên nói.

### Hội thoại:
{conversation}

### Trả lời từng câu (Có/Không + lý do ngắn):
1. Tư vấn (hỏi thông tin chung):
2. Đăng ký (muốn đăng ký mới):
3. Gia hạn (gia hạn dịch vụ):
4. Bổ sung (thêm dịch vụ):
5. Thay đổi (đổi gói/địa chỉ):
6. Di chuyển (chuyển địa điểm):
7. Tạm dừng (tạm ngưng):
8. Khôi phục (mở lại):
9. Thanh lý (kết thúc HĐ):
10. Chuyển đổi (chuyển loại hình):
11. Chuyển nhượng (đổi chủ):
12. Hủy (hủy dịch vụ):
13. Khác:
14. CLDV (internet chậm/lag/mất mạng):
15. CLM (sóng 4G/5G yếu):
16. Cước (thắc mắc cước phí):
17. Hóa đơn (xuất/kiểm tra hóa đơn):
18. CLPV (thái độ phục vụ):
19. Báo hỏng (modem/thiết bị hỏng):
20. Khuyến mại (hỏi ưu đãi):
21. Nâng cấp (upgrade gói/thiết bị):
"""
```

#### So sánh với QLoRA LLM

```
┌──────────────────────────────────────────────────────────────────┐
│               QLoRA LLM (cũ)        LLM-as-Judge (mới)          │
│  Hallucination  Cao (suy luận quá)  Thấp (chỉ Yes/No)          │
│  Parse error    5-10%               ~0% (Yes/No format)         │
│  Confidence     Không có            Có (per label)              │
│  Speaker aware  Không               Có (prompt chỉ định)        │
│  Cost/sample    1 API call          1-3 API calls               │
│  F1 (kỳ vọng)  0.88-0.92           0.90-0.94                   │
│  Training       Cần fine-tune       Zero-shot (không cần train) │
│  Interpretable  CoT dài             Lý do ngắn gọn per label   │
└──────────────────────────────────────────────────────────────────┘
```

#### Ưu điểm và Nhược điểm

| Ưu điểm | Nhược điểm |
|---------|------------|
| ✅ Gần như loại bỏ hallucination | ❌ Chi phí API cao hơn (21 questions) |
| ✅ Parse error ~0% | ❌ Latency cao (~5-10s nếu sequential) |
| ✅ Speaker-aware qua prompt | ❌ Phụ thuộc chất lượng LLM |
| ✅ Zero-shot (không cần training) | ❌ Không có learned representations |
| ✅ Có confidence per label | ❌ 21 câu hỏi vẫn tốn tokens |
| ✅ Interpretable (lý do per label) | |
| ✅ F1 kỳ vọng: 0.90-0.94 | |

---

### THAY THẾ API (GPT/GEMINI) BẰNG LLM OPEN-SOURCE CHẠY LOCAL

> **Quan trọng**: Toàn bộ pipeline LLM-as-Judge và Hybrid Ensemble có thể chạy **100% offline** bằng LLM open-source, không cần API bên ngoài.

#### Danh sách LLM open-source hỗ trợ tiếng Việt (xếp theo khuyến nghị)

```
┌──────────────────────────────────────────────────────────────────────────┐
│  🥇 #1: Qwen 2.5-7B-Instruct (KHUYẾN NGHỊ CAO NHẤT)                   │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  Nhà phát triển:  Alibaba Cloud                            │         │
│  │  Parameters:      7.6B                                     │         │
│  │  Vietnamese:      Chính thức hỗ trợ (1 trong 29 ngôn ngữ) │         │
│  │  License:         Apache 2.0 (thương mại tự do)            │         │
│  │  Context window:  128K tokens                              │         │
│  │  Structured JSON:  Rất tốt (native JSON mode)              │         │
│  │  VRAM (4-bit):    ~4GB (chạy được RTX 3060)               │         │
│  │  VRAM (FP16):     ~16GB (RTX 4090)                        │         │
│  │  Inference:       ~2-3s cho prompt 500 tokens              │         │
│  │  Deploy:          Ollama, vLLM, llama.cpp, LM Studio       │         │
│  │                                                             │         │
│  │  Tại sao #1:                                               │         │
│  │  ✅ Vietnamese chính thức, không phải "multilingual chung" │         │
│  │  ✅ JSON output ổn định → parse 21 câu Yes/No dễ dàng     │         │
│  │  ✅ 128K context → conversation dài bao nhiêu cũng đủ     │         │
│  │  ✅ Apache 2.0 → dùng thương mại thoải mái               │         │
│  │  ✅ QLoRA fine-tune được trên chính model này             │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
│  🥈 #2: Vistral-7B-Chat (Vietnamese-first)                              │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  Nhà phát triển:  Viet-Mistral (Việt Nam)                  │         │
│  │  Base model:      Mistral 7B → continual pre-train Viet    │         │
│  │  Vietnamese:      Native (pre-train trên data Việt sạch)  │         │
│  │  VMLU score:      50.07% (vượt ChatGPT 46.33%)            │         │
│  │  License:         Apache 2.0                               │         │
│  │  VRAM (4-bit):    ~4GB                                    │         │
│  │  Deploy:          LM Studio (GGUF), FastAPI                │         │
│  │                                                             │         │
│  │  Tại sao #2:                                               │         │
│  │  ✅ Model Việt Nam, cho người Việt, hiểu văn hóa VN       │         │
│  │  ✅ VMLU benchmark tốt hơn ChatGPT cho Vietnamese          │         │
│  │  ❌ Context window 8K (ngắn hơn Qwen 128K)               │         │
│  │  ❌ JSON output kém ổn định hơn Qwen                      │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
│  🥉 #3: Llama 3.1-8B-Instruct (Meta)                                   │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  Nhà phát triển:  Meta                                     │         │
│  │  Parameters:      8B                                       │         │
│  │  Vietnamese:      Hỗ trợ (multilingual)                    │         │
│  │  Train data:      15T tokens                               │         │
│  │  VRAM (4-bit):    ~5GB                                    │         │
│  │  Deploy:          Ollama, vLLM, llama.cpp                  │         │
│  │                                                             │         │
│  │  ✅ Ecosystem lớn nhất (nhiều tools, tutorials)            │         │
│  │  ✅ Llama 3 ViettelSolution 8B (đã fine-tune cho Viet)    │         │
│  │  ❌ Vietnamese không phải focus chính                      │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
│  #4: Arcee-VyLinh-3B (Ultra-light)                                      │
│  ┌────────────────────────────────────────────────────────────┐         │
│  │  Parameters:      3B (nhỏ nhất)                            │         │
│  │  Vietnamese:      Native (kết hợp Qwen2.5-3B + VyLinh-SFT)│         │
│  │  VRAM (4-bit):    ~2GB (chạy được laptop không GPU)       │         │
│  │                                                             │         │
│  │  ✅ Siêu nhẹ, deploy trên edge devices                    │         │
│  │  ❌ 3B params → reasoning yếu hơn 7B đáng kể             │         │
│  │  ❌ Không đủ mạnh cho Yes/No reasoning phức tạp           │         │
│  └────────────────────────────────────────────────────────────┘         │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### Bảng so sánh chi tiết

| Tiêu chí | Qwen 2.5-7B | Vistral-7B | Llama 3.1-8B | VyLinh-3B |
|----------|-------------|------------|-------------|-----------|
| Vietnamese quality | Rất tốt | Tốt nhất | Khá | Tốt |
| JSON/Structured output | Rất tốt | TB | Tốt | TB |
| Context window | 128K | 8K | 128K | 32K |
| VRAM (4-bit) | 4GB | 4GB | 5GB | 2GB |
| Inference speed | Nhanh | Nhanh | Nhanh | Rất nhanh |
| Yes/No accuracy (kỳ vọng) | 88-92% | 85-90% | 85-88% | 78-83% |
| QLoRA fine-tune ready | Rất tốt | Tốt | Rất tốt | TB |
| License | Apache 2.0 | Apache 2.0 | Llama 3.1 | Apache 2.0 |
| Community/Docs | Lớn | TB | Lớn nhất | Nhỏ |

#### Deploy Qwen 2.5-7B local (ví dụ)

```python
# ===== CÁCH 1: Dùng Ollama (đơn giản nhất) =====
# Terminal:
# ollama pull qwen2.5:7b-instruct
# ollama serve

import requests

class LocalLLMJudge:
    """
    LLM-as-Judge chạy 100% local bằng Qwen 2.5-7B qua Ollama
    """

    def __init__(self, model_name="qwen2.5:7b-instruct", base_url="http://localhost:11434"):
        self.model = model_name
        self.base_url = base_url

    def ask_yes_no(self, conversation: str, topic_name: str, topic_desc: str) -> dict:
        """Hỏi 1 câu Yes/No cho 1 topic"""

        prompt = f"""Đọc hội thoại sau. CHỈ XÉT những gì KHÁCH HÀNG nói.

Hội thoại:
{conversation}

Câu hỏi: Khách hàng có đề cập vấn đề "{topic_name}" ({topic_desc}) không?
Trả lời JSON: {{"answer": "Có" hoặc "Không", "reason": "lý do ngắn"}}"""

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",  # Force JSON output
                "options": {
                    "temperature": 0.1,
                    "num_predict": 100
                }
            }
        )

        return response.json()["response"]

    def classify_all_topics(self, conversation: str) -> list:
        """
        Hỏi 21 câu Yes/No (batched thành 1 prompt để nhanh hơn)
        """

        topics = [
            ("Tư vấn", "hỏi thông tin chung về dịch vụ"),
            ("Đăng ký", "muốn đăng ký dịch vụ mới"),
            ("Gia hạn", "gia hạn dịch vụ hiện tại"),
            ("Bổ sung", "thêm dịch vụ/gói cước"),
            ("Thay đổi", "đổi gói/địa chỉ/thông tin"),
            ("Di chuyển", "chuyển địa điểm lắp đặt"),
            ("Tạm dừng", "tạm ngưng dịch vụ"),
            ("Khôi phục", "mở lại dịch vụ đã tạm dừng"),
            ("Thanh lý", "kết thúc hợp đồng"),
            ("Chuyển đổi", "chuyển đổi loại hình dịch vụ"),
            ("Chuyển nhượng", "chuyển chủ hợp đồng"),
            ("Hủy", "hủy dịch vụ"),
            ("Khác", "vấn đề không thuộc các mục trên"),
            ("CLDV", "internet chậm/lag/mất mạng/wifi yếu"),
            ("CLM", "sóng 4G/5G yếu/mất sóng di động"),
            ("Cước", "thắc mắc về cước phí/tiền"),
            ("Hóa đơn", "vấn đề hóa đơn/thanh toán"),
            ("CLPV", "thái độ nhân viên/chất lượng phục vụ"),
            ("Báo hỏng", "modem/đầu thu/thiết bị hỏng"),
            ("Khuyến mại", "hỏi về khuyến mãi/ưu đãi"),
            ("Nâng cấp", "nâng cấp gói/tốc độ/thiết bị"),
        ]

        # Batched prompt cho 21 topics cùng lúc
        topics_str = ""
        for i, (name, desc) in enumerate(topics):
            topics_str += f'{i+1}. {name} ({desc})\n'

        prompt = f"""Đọc hội thoại sau. CHỈ XÉT lời của KHÁCH HÀNG (Khach_hang).
KHÔNG xét lời của Bot hay Tư vấn viên.

### Hội thoại:
{conversation}

### Với mỗi chủ đề, trả lời Có hoặc Không:
{topics_str}

Trả lời JSON array, mỗi phần tử có "topic", "answer" (Có/Không), "reason":
"""

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1, "num_predict": 1000}
            }
        )

        # Parse response → multi-hot labels
        result = self._parse_response(response.json()["response"])
        return result

    def _parse_response(self, response_text: str) -> list:
        """Parse JSON response → list of label indices (1-based)"""
        import json
        try:
            data = json.loads(response_text)
            labels = []
            if isinstance(data, list):
                for i, item in enumerate(data):
                    if item.get("answer", "").lower() in ["có", "co", "yes"]:
                        labels.append(i + 1)
            return labels
        except json.JSONDecodeError:
            # Fallback: regex parse
            import re
            labels = []
            for i in range(1, 22):
                pattern = rf'{i}\.\s*\w+.*?(Có|Co|Yes)'
                if re.search(pattern, response_text, re.IGNORECASE):
                    labels.append(i)
            return labels


# ===== CÁCH 2: Dùng vLLM (nhanh hơn, production-ready) =====
# Terminal: vllm serve Qwen/Qwen2.5-7B-Instruct --quantization awq

# ===== CÁCH 3: Dùng llama.cpp + GGUF (nhẹ nhất) =====
# Download GGUF: Qwen2.5-7B-Instruct-Q4_K_M.gguf
# Terminal: ./llama-server -m Qwen2.5-7B-Instruct-Q4_K_M.gguf -c 4096
```

#### QLoRA Fine-tune Qwen 2.5-7B cho Yes/No chính xác hơn

```python
# Fine-tune Qwen trên 1000 samples để trả lời Yes/No chính xác hơn
# cho ĐÚNG 21 topics VNPT

# Training data format:
# {
#   "prompt": "Hội thoại: ...\nCâu hỏi: Khách có đề cập CLDV không?",
#   "response": '{"answer": "Có", "reason": "Khách nói mạng chậm"}'
# }

# → 1000 conversations × 21 topics = 21,000 training examples cho Yes/No
# → Mỗi topic có ~1000 examples (rất đủ cho fine-tune!)
# → QLoRA 4-bit: VRAM ~6GB, train ~1 giờ trên RTX 3060
```

#### Pipeline hoàn chỉnh KHÔNG CẦN API

```
┌──────────────────────────────────────────────────────────────────────────┐
│              PIPELINE 100% OFFLINE (KHÔNG API)                           │
│                                                                          │
│  ┌────────────────────────────────────────────────────────┐             │
│  │  LOCAL GPU SERVER (RTX 3060 6GB trở lên)               │             │
│  │                                                         │             │
│  │  Model 1: ViDeBERTa-base (86M) → 2GB VRAM             │             │
│  │  Model 2: Qwen 2.5-7B-Instruct Q4 → 4GB VRAM         │             │
│  │  Total: ~6GB VRAM (fit trên RTX 3060)                  │             │
│  │                                                         │             │
│  │  Hoặc chạy tuần tự:                                    │             │
│  │  - ViDeBERTa xử lý trước → unload                      │             │
│  │  - Load Qwen cho uncertain cases → xử lý → unload      │             │
│  └────────────────────────────────────────────────────────┘             │
│                                                                          │
│  INPUT: Conversation                                                     │
│       │                                                                  │
│       ▼                                                                  │
│  ┌────────────────────────────────────────────┐                         │
│  │  Stage 1: ViDeBERTa + LAHA (LOCAL)         │                         │
│  │  → Predict 21 labels + confidence          │                         │
│  │  Inference: ~30ms | VRAM: 2GB              │                         │
│  └──────────────────┬─────────────────────────┘                         │
│                     │                                                    │
│          ┌──────────┴──────────┐                                        │
│          │                     │                                        │
│   High confidence        Low confidence                                  │
│   (>0.85)                (<0.85)                                        │
│          │                     │                                        │
│          │                     ▼                                        │
│          │        ┌────────────────────────────────┐                    │
│          │        │  Stage 2: Qwen 2.5-7B (LOCAL)  │                    │
│          │        │  21 câu Yes/No                  │                    │
│          │        │  Inference: ~3s | VRAM: 4GB     │                    │
│          │        └──────────────┬─────────────────┘                    │
│          │                       │                                      │
│          └───────────┬───────────┘                                      │
│                      │                                                   │
│                      ▼                                                   │
│              FINAL PREDICTIONS                                           │
│              F1: 0.90-0.94                                               │
│              Cost: $0 (chỉ tiền điện GPU)                               │
│              Latency: 30ms (easy) / 3s (hard)                           │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### So sánh: API vs Local

```
┌──────────────────────────────────────────────────────────────────┐
│                    API (GPT-4o)        LOCAL (Qwen 2.5-7B)      │
│                                                                  │
│  Chi phí/1000 conv  ~$5-15/ngày        $0 (chỉ tiền điện)      │
│  Latency           ~1-2s               ~2-3s                    │
│  Privacy           Data gửi ra ngoài   Data ở trong công ty     │
│  Uptime            Phụ thuộc API       100% tự kiểm soát       │
│  Vietnamese F1     ~92-95%             ~88-92% (zero-shot)      │
│                                        ~90-94% (sau fine-tune)  │
│  Cần internet      Có                  Không                    │
│  Scale             Tự scale            Cần thêm GPU             │
│  Bảo mật           Rủi ro data leak   An toàn tuyệt đối       │
│                                                                  │
│  → Với VNPT (công ty viễn thông): LOCAL là lựa chọn đúng      │
│  → Data khách hàng KHÔNG NÊN gửi ra API bên ngoài             │
│  → Fine-tune Qwen trên data VNPT → chất lượng tiệm cận API   │
└──────────────────────────────────────────────────────────────────┘
```

---

### SO SÁNH 5 PHƯƠNG PHÁP MỚI VỚI 10 PHƯƠNG PHÁP CŨ

| # | Phương pháp | F1 (1000 spl) | Small Data | Dialogue-aware | Vietnamese | Cost |
|---|-------------|---------------|------------|----------------|------------|------|
| 11 | **SetFit** | 0.83-0.88 | Rất tốt | Không | Multilingual | $ |
| 12 | **LAHA** | 0.85-0.90 | Tốt | Không (cần adapt) | Cần PhoBERT | $ |
| 13 | **ViDeBERTa** | 0.82-0.87 | Tốt | Không | Native Viet ✅ | $ |
| 14 | **CFPL** | 0.85-0.90 | Rất tốt | Có ✅ | Cần adapt | $ |
| 15 | **LLM-as-Judge** | **0.90-0.94** | Rất tốt | Có (prompt) ✅ | Có ✅ | $$$ |

### KHUYẾN NGHỊ CUỐI CÙNG (CẬP NHẬT)

Với 1000 samples, tiếng Việt, 21 labels, multi-turn dialogue, **yêu cầu chất lượng cao nhất**:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                                                                          │
│  🥇 #1: LLM-as-Judge Decomposed                                        │
│      F1: 0.90-0.94 | Zero-shot | Speaker-aware | No hallucination      │
│      → Tốt nhất về chất lượng, không cần training                       │
│      → Nhược: Chi phí API, latency                                      │
│                                                                          │
│  🥈 #2: ViDeBERTa + LAHA + LLM-as-Judge (Hybrid mới)                   │
│      ViDeBERTa encode → LAHA word-label attention → confident cases     │
│      Uncertain cases → LLM-as-Judge decomposed                          │
│      F1: 0.92-0.95 | Nhanh cho easy cases | Chính xác cho hard cases   │
│      → Tốt nhất overall, cân bằng cost-quality                         │
│                                                                          │
│  🥉 #3: SetFit multilingual + Focal Loss                               │
│      F1: 0.83-0.88 | Train 30 giây | VRAM 2GB | Offline hoàn toàn     │
│      → Tốt nhất cho deployment nhẹ, không cần API                      │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 12.6 PHÂN TÍCH NHƯỢC ĐIỂM LỚN NHẤT CỦA CÁC PHƯƠNG PHÁP

> **Mục tiêu**: Chỉ rõ **tại sao** mỗi phương pháp có thể **phát hiện sai hoặc bỏ sót topic** trong cuộc hội thoại VNPT, đặc biệt với đặc thù dữ liệu tiếng Việt, multi-turn, multi-label.

---

### A. VẤN ĐỀ CỐT LÕI CHUNG CỦA TẤT CẢ PHƯƠNG PHÁP

Trước khi phân tích từng phương pháp, cần hiểu 4 thách thức lớn mà **không phương pháp nào giải quyết hoàn hảo**:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    4 THÁCH THỨC CỐT LÕI                                │
│                                                                         │
│  ① IMPLICIT TOPIC (Topic ẩn)                                           │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Khách: "Modem nhà em sáng đèn đỏ, máy tính không vào web"  │     │
│  │                                                                │     │
│  │  Con người hiểu: → CLDV (mất mạng) + Báo hỏng (modem lỗi)   │     │
│  │  Model thấy: "sáng đèn đỏ" → KHÔNG có keyword rõ ràng       │     │
│  │             "không vào web" → có thể CLDV hoặc Báo hỏng?     │     │
│  │                                                                │     │
│  │  → Khách KHÔNG NÓI THẲNG "mạng hỏng", mà MÔ TẢ triệu chứng │     │
│  │  → Model cần SUY LUẬN từ triệu chứng → topic                 │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  ② TOPIC OVERLAP (Topic chồng lấn)                                     │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  "Internet chậm" → CLDV hay CLM?                               │     │
│  │  "Đổi sang gói cao hơn" → Thay đổi hay Nâng cấp?              │     │
│  │  "Muốn thêm gói truyền hình" → Bổ sung hay Đăng ký?           │     │
│  │  "Tạm dừng rồi hủy luôn" → Tạm dừng hay Hủy?                 │     │
│  │                                                                │     │
│  │  → Ranh giới giữa các topic rất MỜ                            │     │
│  │  → Con người cũng có thể gán nhãn khác nhau                    │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  ③ TOPIC CHUYỂN ĐỔI GIỮA CÁC TURN (Topic shift)                      │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  [1] Khách: "Mạng chậm quá" → CLDV                            │     │
│  │  [2] Bot: "Dạ, cho em xin thông tin"                          │     │
│  │  [3] Khách: "À mà cước tháng này sao 500k?" → Cước           │     │
│  │  [4] TVV: "Dạ em kiểm tra"                                    │     │
│  │  [5] Khách: "Cho tôi hủy luôn đi" → Hủy                      │     │
│  │                                                                │     │
│  │  → 3 topics xuất hiện ở 3 turns KHÁC NHAU                     │     │
│  │  → Model phải nhớ/liên kết tất cả, không chỉ turn cuối       │     │
│  │  → Nếu model chỉ chú ý turn cuối → bỏ sót CLDV, Cước        │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  ④ NOISE TỪ BOT/TVV (Thông tin nhiễu)                                 │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  [1] Khách: "Mạng chậm" → CLDV                                │     │
│  │  [2] Bot: "Quý khách có muốn đăng ký gói mới không ạ?"       │     │
│  │  [3] Bot: "Hiện có chương trình khuyến mại giảm 50%"          │     │
│  │  [4] Khách: "Không, tôi chỉ muốn sửa mạng"                   │     │
│  │                                                                │     │
│  │  → Bot NÓI VỀ "đăng ký", "khuyến mại"                        │     │
│  │  → Nhưng khách KHÔNG YÊU CẦU đăng ký hay khuyến mại          │     │
│  │  → Model có thể FALSE POSITIVE: gán nhãn Đăng ký, Khuyến mại │     │
│  │  → Chỉ nên gán: CLDV (vấn đề thực sự của khách)             │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### B. NHƯỢC ĐIỂM LỚN NHẤT CỦA TỪNG PHƯƠNG PHÁP

#### B.1 PhoBERT Baseline - "Nhìn cây mà không thấy rừng"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: KHÔNG HIỂU CẤU TRÚC HỘI THOẠI               │
│                                                                         │
│  PhoBERT xem toàn bộ conversation như 1 đoạn text DÀI:                │
│                                                                         │
│  Input: "Khách_hàng: mạng chậm [SEP] Bot: Vâng ạ [SEP] Khách: cước..." │
│                                                                         │
│  Vấn đề 1: KHÔNG PHÂN BIỆT SPEAKER                                    │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  "Bot: Quý khách muốn đăng ký gói mới không?"                 │     │
│  │  PhoBERT thấy: "đăng ký gói mới" → predict Đăng ký ❌         │     │
│  │                                                                │     │
│  │  Thực tế: Bot hỏi, khách KHÔNG muốn đăng ký                   │     │
│  │  → FALSE POSITIVE vì không biết ai nói                        │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: GIỚI HẠN 256 TOKENS                                        │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Conversation dài 8-10 turns → dễ vượt 256 tokens             │     │
│  │  PhoBERT cắt phần cuối → MẤT THÔNG TIN                       │     │
│  │                                                                │     │
│  │  Nếu khách nói topic "Hủy" ở turn cuối → bị cắt → bỏ sót    │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: [CLS] POOLING QUÁ THÔ                                      │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Nén toàn bộ conversation (~200 từ) vào 1 vector [CLS] 768d  │     │
│  │  → Mất thông tin chi tiết về từng vấn đề                      │     │
│  │  → Conversation có 3 topics nhưng [CLS] chỉ "nhớ" 1-2       │     │
│  │                                                                │     │
│  │  Đặc biệt tệ khi 1 topic chỉ xuất hiện ở 1-2 từ:            │     │
│  │  "...mạng chậm quá, cước cao, à cho hỏi khuyến mại..."       │     │
│  │    ├─ CLDV (nhiều context) → nhớ ✅                           │     │
│  │    ├─ Cước (ít context) → có thể nhớ ✅                       │     │
│  │    └─ Khuyến mại (chỉ 2 từ) → dễ quên ❌                     │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Hay bỏ sót topic "nhỏ", hay gán nhầm từ Bot/TVV nói     │
│  → F1 thấp nhất trong các phương pháp: 0.75-0.80                      │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.2 Hierarchical Dialogue - "Quên đầu quên đuôi"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: BiGRU SEQUENTIAL BIAS + VANISHING CONTEXT     │
│                                                                         │
│  Vấn đề 1: RECENCY BIAS (thiên lệch về turns cuối)                    │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  BiGRU xử lý tuần tự: utt_1 → utt_2 → ... → utt_8          │     │
│  │                                                                │     │
│  │  Với GRU, thông tin từ turn đầu bị "pha loãng" qua mỗi step  │     │
│  │  Turn 1: "mạng chậm" (CLDV) → mạnh                          │     │
│  │  Turn 4: vẫn nhớ "mạng chậm" → trung bình                   │     │
│  │  Turn 8: gần như quên "mạng chậm" → yếu                      │     │
│  │                                                                │     │
│  │  Attention CÓ THỂ bù, nhưng attention cũng có thể bị         │     │
│  │  dominate bởi turns cuối (vì GRU output turns cuối mạnh hơn) │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: ATTENTION COLLAPSE (attention tập trung sai)               │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Với 200 samples, attention weights dễ bị overfit:            │     │
│  │                                                                │     │
│  │  Training set: phần lớn topic "Cước" xuất hiện ở turn 3      │     │
│  │  → Attention HỌC: "luôn chú ý turn 3 khi detect Cước"        │     │
│  │  → Test set: topic Cước xuất hiện ở turn 1 → BỎ SÓT         │     │
│  │                                                                │     │
│  │  Attention không generalize tốt khi data ít                   │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: ĐỘC LẬP GIỮA CÁC UTTERANCE KHI ENCODE                   │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Utterance encoder (PhoBERT) encode TỪNG câu ĐỘC LẬP:       │     │
│  │                                                                │     │
│  │  [3] Khách: "Cái đó bao nhiêu tiền?"                          │     │
│  │  → PhoBERT encode: "cái đó bao nhiêu tiền" → ??? topic gì?  │     │
│  │                                                                │     │
│  │  "Cái đó" là gì? Cần context từ turn trước:                   │     │
│  │  [2] TVV: "Hiện có gói 200Mbps với cam kết 12 tháng"         │     │
│  │  → "Cái đó" = gói 200Mbps → topic: Tư vấn hoặc Đăng ký     │     │
│  │                                                                │     │
│  │  Nhưng utterance encoder KHÔNG thấy turn [2] khi encode [3]  │     │
│  │  → Mất cross-utterance reference (đại từ, chỉ thị)           │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Bỏ sót topics ở turns đầu, sai khi có anaphora/coreference│
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.3 CrossAttention Topic-Aware - "Biết tên mà không biết mặt"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: PHỤ THUỘC TOPIC DESCRIPTIONS                  │
│                                                                         │
│  Vấn đề 1: TOPIC DESCRIPTION KHÔNG ĐẦY ĐỦ                            │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Topic description: "CLDV - Chất lượng dịch vụ Internet"      │     │
│  │                                                                │     │
│  │  Khách nói: "Xem YouTube cứ bị loading hoài"                  │     │
│  │  → CLDV, nhưng description không có keyword "YouTube", "loading"│     │
│  │  → Cross-attention score giữa "loading" và "CLDV" THẤP       │     │
│  │  → BỎ SÓT                                                     │     │
│  │                                                                │     │
│  │  Khách nói: "Cắm dây mạng vào không nhận"                     │     │
│  │  → CLDV hoặc Báo hỏng, nhưng description đều không có        │     │
│  │    keyword "cắm dây mạng"                                     │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: ATTENTION NOISE TRÊN SEQUENCE DÀI                          │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Cross-attention tính score cho TỪNG TOKEN trong conversation  │     │
│  │  Conversation 200 tokens: phần lớn là noise (lời chào,        │     │
│  │  filler words, Bot hỏi thông tin...)                           │     │
│  │                                                                │     │
│  │  "Dạ vâng ạ cho em xin số thuê bao nha mạng chậm quá"        │     │
│  │   ↑noise↑  ↑noise↑      ↑noise↑       ↑signal↑               │     │
│  │                                                                │     │
│  │  Attention phải "tìm kim trong đống rơm"                      │     │
│  │  → Dễ bị noise tokens dominate attention weights              │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: TOPIC CÓ NHIỀU Ý NGHĨA (Polysemy)                         │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Topic "Thay đổi":                                             │     │
│  │  - Đổi gói cước                                               │     │
│  │  - Đổi địa chỉ lắp đặt                                       │     │
│  │  - Đổi tên hợp đồng                                           │     │
│  │  - Đổi số điện thoại                                          │     │
│  │                                                                │     │
│  │  1 topic embedding KHÔNG THỂ represent tất cả ý nghĩa        │     │
│  │  → Chỉ attend tốt với 1-2 loại "thay đổi", bỏ sót loại khác │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Topic mô tả chung chung → miss, topic đa nghĩa → sai     │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.4 QLoRA LLM - "Thông minh nhưng hay ảo tưởng"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: HALLUCINATION + FORMAT INSTABILITY             │
│                                                                         │
│  Vấn đề 1: HALLUCINATION (Bịa topic không có)                         │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Khách: "Mạng nhà em chập chờn"                                │     │
│  │                                                                │     │
│  │  LLM phân tích (Chain-of-Thought):                             │     │
│  │  "- Khách nói mạng chập chờn → CLDV (14) ✅                   │     │
│  │   - Mạng chập chờn có thể do modem → Báo hỏng (19) ❌         │     │
│  │   - Khách có thể muốn nâng cấp → Nâng cấp (21) ❌"            │     │
│  │                                                                │     │
│  │  LLM SUY LUẬN QUÁ ĐÀ (over-reasoning):                       │     │
│  │  Khách CHỈ NÓI mạng chập chờn, KHÔNG NÓI modem hỏng          │     │
│  │  LLM tự suy ra "có thể do modem" → FALSE POSITIVE             │     │
│  │                                                                │     │
│  │  → Đặc biệt nguy hiểm khi CoT "tư duy" quá nhiều             │     │
│  │  → Thêm labels mà khách KHÔNG hề đề cập                       │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: OUTPUT FORMAT KHÔNG ỔN ĐỊNH                                │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Kỳ vọng: "Kết luận: [14, 16]"                                │     │
│  │                                                                │     │
│  │  Thực tế LLM có thể trả về:                                   │     │
│  │  - "Labels: 14, 16" (thiếu brackets)                          │     │
│  │  - "CLDV và Cước" (tên thay vì số)                            │     │
│  │  - "[14], [16]" (format sai)                                   │     │
│  │  - "Kết luận:\n- CLDV (14)\n- Cước (16)" (multi-line)         │     │
│  │  - "" (response trống khi confused)                            │     │
│  │                                                                │     │
│  │  → Parse fail → mất prediction hoàn toàn                      │     │
│  │  → Khoảng 5-10% predictions bị parse error                    │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: SMALL DATA FINE-TUNING OVERFIT                             │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  200 samples fine-tune 7B model → MEMORIZATION                │     │
│  │                                                                │     │
│  │  Training: "mạng chậm" → [14, 16] (vì training data          │     │
│  │            thường có "mạng chậm" đi kèm "cước")              │     │
│  │  Test: "mạng chậm" → [14, 16] ← nhưng test case chỉ có CLDV │     │
│  │                                                                │     │
│  │  → Model memorize label combinations thay vì hiểu logic      │     │
│  │  → QLoRA giảm overfit (ít params), nhưng KHÔNG loại bỏ hoàn toàn│
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 4: KHÔNG CÓ CALIBRATED CONFIDENCE                             │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  LLM output: "[14, 16]" → Binary, KHÔNG có probability       │     │
│  │                                                                │     │
│  │  Không biết model "chắc chắn" 14 bao nhiêu % và 16 bao nhiêu %│     │
│  │  → Không thể threshold optimization                           │     │
│  │  → Không thể confidence-based routing cho Hybrid              │     │
│  │  → "All or nothing" prediction                                │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Hay thêm labels thừa (hallucination), format không ổn định│
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.5 Hybrid Ensemble - "Mạnh nhưng phức tạp"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: ERROR PROPAGATION + ROUTING FAILURE           │
│                                                                         │
│  Vấn đề 1: ENCODER SAI → ROUTING SAI → LLM KHÔNG ĐƯỢC GỌI           │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Step 1: PhoBERT predict → confidence = 0.85 (CAO)            │     │
│  │          Labels predicted: [14]                                │     │
│  │  Step 2: Confidence > 0.8 → KHÔNG GỌI LLM                    │     │
│  │  Step 3: Final: [14]                                          │     │
│  │                                                                │     │
│  │  Thực tế: Labels đúng = [14, 16]                               │     │
│  │  PhoBERT TỰ TIN SAI → bỏ sót label 16 (Cước)                │     │
│  │  Vì confident nên LLM không được gọi để correct              │     │
│  │                                                                │     │
│  │  → "Overconfident encoder" = điểm mù nguy hiểm nhất          │     │
│  │  → Model sai MÀ TỰ TIN mình đúng                             │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: ENSEMBLE CONFLICT (2 model trái ngược)                     │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  PhoBERT predict: [14, 16, 19]                                 │     │
│  │  LLM predict:     [14, 3]                                     │     │
│  │                                                                │     │
│  │  Conflict ở labels: 16, 19 (PhoBERT only) vs 3 (LLM only)    │     │
│  │                                                                │     │
│  │  Ensemble rule: "Trust LLM more" → Final: [14, 3]            │     │
│  │  Nhưng thực tế đúng: [14, 16] → cả 2 đều SAI PARTIAL        │     │
│  │                                                                │     │
│  │  → Không có rule nào hoàn hảo khi 2 model conflict           │     │
│  │  → Ensemble có thể TỆ HƠN single model trong edge cases      │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: LATENCY INCONSISTENCY (Tốc độ bất nhất)                   │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Easy case: 50ms (encoder only)                                │     │
│  │  Hard case: 3-5 giây (encoder + LLM + self-consistency)       │     │
│  │                                                                │     │
│  │  → 60x chênh lệch tốc độ giữa 2 loại                         │     │
│  │  → Khó design hệ thống real-time với SLA ổn định              │     │
│  │  → User experience không nhất quán                            │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Overconfident routing, ensemble conflict, latency spike    │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.6 DialogueGCN - "Đồ thị cứng nhắc"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: FIXED GRAPH TOPOLOGY + SPARSE EDGES           │
│                                                                         │
│  Vấn đề 1: EDGE TYPES ĐƯỢC HARD-CODE                                  │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  3 edge types cố định:                                         │     │
│  │  - Sequential (liền kề)                                       │     │
│  │  - Same speaker                                                │     │
│  │  - Context window (±2)                                        │     │
│  │                                                                │     │
│  │  THIẾU các quan hệ quan trọng:                                │     │
│  │  - Coreference: "cái đó" → refer tới turn trước              │     │
│  │  - Causal: "mạng chậm" gây ra "muốn hủy"                    │     │
│  │  - Topic shift: turn 3 chuyển sang topic mới                  │     │
│  │                                                                │     │
│  │  → Graph KHÔNG CAPTURE hết quan hệ semantic                   │     │
│  │  → Chỉ capture quan hệ structural (vị trí, speaker)          │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: SHORT CONVERSATIONS = SPARSE GRAPH                         │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Conversation 3-4 turns → Graph chỉ có 3-4 nodes             │     │
│  │  → Rất ít edges → GCN message passing KHÔNG HIỆU QUẢ        │     │
│  │  → 2 layers GCN trên graph 4 nodes = gần như fully-connected │     │
│  │  → Không khác gì mean pooling, lãng phí complexity           │     │
│  │                                                                │     │
│  │  GCN chỉ thực sự mạnh khi graph LỚN (>10 nodes)             │     │
│  │  → Hầu hết conversations trong data chỉ có 4-6 turns         │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Overkill cho short conversations, miss semantic relations  │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.7 RAG Classification - "Chỉ giỏi bắt chước"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: RETRIEVAL BIAS + DATABASE COVERAGE            │
│                                                                         │
│  Vấn đề 1: DATABASE QUÁ NHỎ (200 samples)                            │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  200 conversations / 21 topics → ~10 examples mỗi topic      │     │
│  │                                                                │     │
│  │  New conversation: "Mạng 5G ở quận Cầu Giấy yếu quá"        │     │
│  │  → Tìm top-5 similar, nhưng database KHÔNG CÓ conversation   │     │
│  │    nào nói về 5G ở Cầu Giấy                                  │     │
│  │  → Retrieved examples có similarity thấp (<0.7)              │     │
│  │  → LLM nhận được ví dụ KHÔNG LIÊN QUAN → predict sai        │     │
│  │                                                                │     │
│  │  RAG phụ thuộc VÀO CHÍNH DATA → nhỏ data = nhỏ coverage     │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: SURFACE SIMILARITY ≠ LABEL SIMILARITY                     │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Query: "Tôi muốn chuyển gói cước từ 200k sang 300k"         │     │
│  │  → Labels đúng: [Thay đổi] hoặc [Nâng cấp]                   │     │
│  │                                                                │     │
│  │  Retrieved (high similarity do chứa "gói cước"):              │     │
│  │  1. "Gói cước 200k có bao nhiêu data?" → [Tư vấn] ❌         │     │
│  │  2. "Cước 300k sao thu 350k?" → [Cước] ❌                     │     │
│  │  3. "Muốn hủy gói cước hiện tại" → [Hủy] ❌                  │     │
│  │                                                                │     │
│  │  Giống nhau về TỪ NGỮ nhưng KHÁC HOÀN TOÀN về ý định!       │     │
│  │  → Surface-level embedding similarity ≠ intent similarity     │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: "Garbage in, garbage out" khi database nhỏ/không đại diện │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.8 Contrastive Learning - "Kéo gần đẩy xa nhưng ai gần ai?"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: MULTI-LABEL POSITIVE DEFINITION               │
│                                                                         │
│  Vấn đề 1: KHÔNG CÓ "POSITIVE" HOÀN HẢO CHO MULTI-LABEL             │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Conversation A: labels [14, 16]    (CLDV + Cước)             │     │
│  │  Conversation B: labels [14, 19]    (CLDV + Báo hỏng)        │     │
│  │  Conversation C: labels [16, 17]    (Cước + Hóa đơn)         │     │
│  │                                                                │     │
│  │  A với B: overlap label 14 → positive? Nhưng khác 16 vs 19   │     │
│  │  A với C: overlap label 16 → positive? Nhưng khác 14 vs 17   │     │
│  │                                                                │     │
│  │  IoU(A,B) = 1/3 = 0.33                                       │     │
│  │  IoU(A,C) = 1/3 = 0.33                                       │     │
│  │  → B và C "giống" A NHƯ NHAU, nhưng giống theo CÁCH KHÁC    │     │
│  │                                                                │     │
│  │  Contrastive loss KÉO A gần B VÀ gần C cùng mức             │     │
│  │  → Embedding A mâu thuẫn: phải gần cả B lẫn C               │     │
│  │  → Embedding space BỊ MÂU THUẪN, không clean clusters       │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: BATCH SIZE NHỎ (vì data ít) → IẾU NEGATIVES              │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Contrastive learning CẦN NHIỀU negatives để học tốt          │     │
│  │  Batch size 16 → chỉ có 15 negatives                          │     │
│  │  200 samples total → 12-13 batches                             │     │
│  │                                                                │     │
│  │  → Quá ít negatives → embedding space KHÔNG discriminative    │     │
│  │  → Model không học được phân biệt tốt giữa các topic clusters │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Embedding space mâu thuẫn cho multi-label, ít negatives   │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.9 Mamba SSM - "Nhanh nhưng mù"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: KHÔNG CÓ PRE-TRAINED VIETNAMESE + NO ATTENTION│
│                                                                         │
│  Vấn đề 1: KHÔNG CÓ PRE-TRAINED MODEL CHO TIẾNG VIỆT                 │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  PhoBERT: Pre-trained trên 20GB text Việt → hiểu ngữ pháp,   │     │
│  │           từ vựng, ngữ cảnh tiếng Việt                        │     │
│  │                                                                │     │
│  │  Mamba: KHÔNG CÓ pre-trained Vietnamese model!                │     │
│  │  → Phải train from scratch hoặc dùng PhoBERT + Mamba hybrid  │     │
│  │  → Train from scratch với 200 samples = THẤT BẠI chắc chắn   │     │
│  │  → Hybrid approach = vẫn phụ thuộc PhoBERT                    │     │
│  │                                                                │     │
│  │  → Mamba KHÔNG THỂ thay thế PhoBERT làm encoder cho Vietnamese│     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: KHÔNG CÓ ATTENTION WEIGHTS                                 │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Mamba dùng hidden state, KHÔNG tính attention giữa tokens    │     │
│  │                                                                │     │
│  │  → Không thể visualize "model chú ý từ nào?"                 │     │
│  │  → Không thể debug "tại sao predict label này?"              │     │
│  │  → Không thể dùng cho Topic-Aware attention approach          │     │
│  │                                                                │     │
│  │  Trong production VNPT, cần giải thích prediction cho QA team │     │
│  │  → Mamba = hộp đen, không explain được                        │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Không dùng standalone cho Vietnamese, không interpretable  │
└─────────────────────────────────────────────────────────────────────────┘
```

#### B.10 Mixture of Experts - "Chuyên gia nhưng thiếu data"

```
┌─────────────────────────────────────────────────────────────────────────┐
│  NHƯỢC ĐIỂM CHẾT NGƯỜI: EXPERT COLLAPSE + NOT ENOUGH DATA             │
│                                                                         │
│  Vấn đề 1: EXPERT COLLAPSE (Tất cả traffic vào 1 expert)             │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  4 experts, nhưng sau training:                                │     │
│  │  Expert 0: xử lý 80% samples (dominant)                       │     │
│  │  Expert 1: xử lý 15% samples                                  │     │
│  │  Expert 2: xử lý 4% samples                                   │     │
│  │  Expert 3: xử lý 1% samples (gần như chết)                    │     │
│  │                                                                │     │
│  │  Load balancing loss giúp nhưng KHÔNG ĐẢM BẢO đồng đều      │     │
│  │  → Expert 3 không đủ data để học → predict tệ cho các topics  │     │
│  │    nó phụ trách                                                │     │
│  │  → Thực chất MoE trở thành 1 single model (Expert 0)         │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 2: 200 SAMPLES / 4 EXPERTS = 50 SAMPLES MỖI EXPERT          │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Mỗi expert chỉ thấy ~50 samples (nếu balanced)              │     │
│  │  → QUÁ ÍT để mỗi expert chuyên biệt hóa tốt                 │     │
│  │  → Experts không đủ data để phân biệt các topics trong nhóm   │     │
│  │                                                                │     │
│  │  Expert "Kỹ thuật" cần phân biệt: CLDV vs CLM vs Báo hỏng   │     │
│  │  Nhưng chỉ có ~20 samples cho cả 3 topics → impossible       │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  Vấn đề 3: MULTI-LABEL → ROUTING AMBIGUITY                           │
│  ┌───────────────────────────────────────────────────────────────┐     │
│  │  Conversation có labels [14, 16] (CLDV + Cước)                │     │
│  │  Expert 1: Kỹ thuật (xử lý CLDV)                              │     │
│  │  Expert 2: Tài chính (xử lý Cước)                             │     │
│  │                                                                │     │
│  │  Router phải route tới CẢ HAI experts                         │     │
│  │  Nhưng top-K=2 chỉ lấy 2 → nếu 3 topics thuộc 3 nhóm khác? │     │
│  │                                                                │     │
│  │  Labels [14, 16, 19]: CLDV(Kỹ thuật) + Cước(Tài chính) +    │     │
│  │                        Báo hỏng(Kỹ thuật)                     │     │
│  │  Top-2 experts = Kỹ thuật + Tài chính ✅                      │     │
│  │                                                                │     │
│  │  Labels [14, 16, 2]: CLDV(KT) + Cước(TC) + Đăng ký(Dịch vụ) │     │
│  │  Top-2 experts = chỉ chọn 2/3 nhóm → BỎ SÓT 1 nhóm ❌      │     │
│  └───────────────────────────────────────────────────────────────┘     │
│                                                                         │
│  → Kết quả: Expert collapse, data per expert quá ít, routing sai      │
│    cho multi-label spanning nhiều nhóm                                  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### C. BẢNG TỔNG HỢP NHƯỢC ĐIỂM VÀ TÁC ĐỘNG

| # | Phương pháp | Nhược điểm lớn nhất | Hậu quả cụ thể | Mức độ |
|---|------------|---------------------|-----------------|--------|
| 1 | PhoBERT Baseline | Không phân biệt speaker, cắt text | False positive từ Bot/TVV, miss topic cuối | Nghiêm trọng |
| 2 | Hierarchical | Recency bias, encode độc lập | Quên topic turn đầu, miss coreference | Trung bình |
| 3 | CrossAttention | Phụ thuộc topic description | Miss khi khách dùng từ ngoài description | Trung bình |
| 4 | QLoRA LLM | Hallucination, format không ổn | Thêm labels thừa, parse error 5-10% | Trung bình |
| 5 | Hybrid Ensemble | Overconfident routing, conflict | Encoder sai + tự tin = không gọi LLM sửa | Nhẹ-TB |
| 6 | DialogueGCN | Fixed edges, graph nhỏ | Không capture semantic relations | Trung bình |
| 7 | RAG | Database nhỏ, surface similarity | Retrieve ví dụ không liên quan → sai | Nghiêm trọng |
| 8 | Contrastive | Multi-label positive mâu thuẫn | Embedding space rối, ít negatives | Trung bình |
| 9 | Mamba SSM | Không pre-trained Vietnamese | Phải train from scratch = fail | Nghiêm trọng |
| 10 | MoE | Expert collapse, 50 samples/expert | 1 expert dominate, overfit | Nghiêm trọng |

### D. NHƯỢC ĐIỂM NÀO THỰC SỰ "GIẾT" CHẤT LƯỢNG NHẤT?

```
┌──────────────────────────────────────────────────────────────────────────┐
│              XẾP HẠNG 5 VẤN ĐỀ NGHIÊM TRỌNG NHẤT                      │
│              (ảnh hưởng nhiều nhất tới F1 score)                         │
│                                                                          │
│  #1  IMPLICIT TOPICS + KHÔNG SUY LUẬN ĐƯỢC                              │
│      Ảnh hưởng: PhoBERT, Hierarchical, CrossAttention, DialogueGCN     │
│      → Tất cả encoder-based models đều yếu khi topic ẩn                │
│      → Chỉ LLM mới suy luận "triệu chứng → topic" tốt                │
│      → Ước tính giảm F1: 0.05-0.10                                     │
│                                                                          │
│  #2  FALSE POSITIVE TỪ BOT/TVV                                          │
│      Ảnh hưởng: PhoBERT, Mamba, RAG                                    │
│      → Bot đề cập "đăng ký", "khuyến mại" → model gán nhầm           │
│      → Chỉ models có speaker awareness mới tránh được                  │
│      → Ước tính giảm F1: 0.03-0.08                                     │
│                                                                          │
│  #3  BỎ SÓT TOPIC "NHỎ" TRONG MULTI-LABEL                             │
│      Ảnh hưởng: TẤT CẢ phương pháp                                     │
│      → Conversation 3 topics: 1 topic chính + 2 topic phụ              │
│      → Model dễ tìm topic chính, nhưng miss topic phụ                  │
│      → Đặc biệt khi topic phụ chỉ có 1-2 từ trong conversation        │
│      → Ước tính giảm F1: 0.05-0.12                                     │
│                                                                          │
│  #4  SMALL DATA (200 SAMPLES) → OVERFIT                                │
│      Ảnh hưởng: TẤT CẢ phương pháp training-based                      │
│      → 200 samples / 21 labels = ~10 samples mỗi label                │
│      → Labels hiếm (Chuyển nhượng, Tạm dừng) có thể chỉ 2-3 samples  │
│      → Model KHÔNG HỌC ĐƯỢC labels hiếm                                │
│      → Ước tính giảm F1 macro: 0.08-0.15                               │
│                                                                          │
│  #5  TOPIC OVERLAP (ranh giới mờ)                                       │
│      Ảnh hưởng: TẤT CẢ phương pháp                                     │
│      → "Thay đổi" vs "Nâng cấp" vs "Chuyển đổi"                       │
│      → Ngay cả human annotator cũng không đồng nhất                    │
│      → Inter-annotator agreement thấp → upper bound F1 < 1.0           │
│      → Ước tính: ceiling F1 chỉ khoảng 0.93-0.96                      │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### E. GIẢI PHÁP ĐỀ XUẤT CHO TỪNG VẤN ĐỀ

| Vấn đề | Giải pháp tốt nhất | Phương pháp nào giải quyết? |
|--------|--------------------|-----------------------------|
| Implicit topics | Chain-of-Thought reasoning | QLoRA LLM, Hybrid Ensemble |
| False positive từ Bot/TVV | Speaker-aware encoding | Hierarchical, DialogueGCN |
| Bỏ sót topic nhỏ | Topic-aware attention | CrossAttention, Hybrid |
| Small data overfit | Transfer learning + augmentation | QLoRA (pre-trained LLM), RAG (zero-shot) |
| Topic overlap | Explicit topic definitions + CoT | QLoRA với detailed prompt |

**→ Không phương pháp đơn lẻ nào giải quyết tất cả 5 vấn đề!**
**→ Đó là lý do Hybrid Ensemble (kết hợp nhiều phương pháp) đạt F1 cao nhất.**

---

## 13. TỔNG KẾT SO SÁNH VÀ LỰA CHỌN

### 13.1 Bảng so sánh tổng hợp 15 phương pháp (cập nhật 1000 samples)

| # | Phương pháp | F1 Score | Inference | VRAM | Phức tạp | Chi phí | 1000 Samples |
|---|-------------|----------|-----------|------|----------|---------|--------------|
| 1 | PhoBERT Baseline | 0.78-0.83 | ~50ms | 4GB | Thấp | $ | Khá |
| 2 | Hierarchical Dialogue | 0.82-0.87 | ~100ms | 6GB | TB | $ | Khá |
| 3 | CrossAttention Topic | 0.84-0.88 | ~150ms | 8GB | TB-Cao | $ | Tốt |
| 4 | QLoRA LLM | 0.88-0.92 | ~3s | 8GB | TB | $$ | Rất tốt |
| 5 | Hybrid Ensemble (cũ) | 0.92-0.95 | ~0.1-3s | 16GB | Cao | $$$ | Rất tốt |
| 6 | DialogueGCN | 0.84-0.88 | ~200ms | 8GB | Cao | $ | TB |
| 7 | RAG Classification | 0.86-0.90 | ~2s | 4GB | TB | $$ | Tốt |
| 8 | Contrastive Learning | 0.84-0.88 | ~50ms | 6GB | TB-Cao | $ | Tốt |
| 9 | Mamba SSM | 0.82-0.86 | ~30ms | 6GB | TB | $ | TB |
| 10 | Mixture of Experts | 0.85-0.89 | ~100ms | 8GB | Cao | $ | TB-Tốt |
| **11** | **SetFit** | **0.83-0.88** | **~50ms** | **2GB** | **Thấp** | **$** | **Rất tốt** |
| **12** | **LAHA** | **0.85-0.90** | **~100ms** | **4GB** | **TB** | **$** | **Tốt** |
| **13** | **ViDeBERTa + Focal** | **0.84-0.88** | **~30ms** | **2GB** | **Thấp** | **$** | **Tốt** |
| **14** | **CFPL Prototype** | **0.86-0.91** | **~200ms** | **6GB** | **TB-Cao** | **$** | **Rất tốt** |
| **15** | **LLM-as-Judge** | **0.90-0.94** | **~5s** | **-** | **TB** | **$$$** | **Rất tốt** |

> **TB** = Trung bình. F1 scores đã cập nhật cho 1000 samples (tăng ~0.02-0.03 so với 200 samples).

### 13.2 Ma trận đánh giá theo tiêu chí

```
┌──────────────────────────────────────────────────────────────────────────┐
│                RADAR CHART: SO SÁNH 5 PHƯƠNG PHÁP HÀNG ĐẦU            │
│                                                                          │
│              Chất lượng (F1)                                             │
│                   ▲                                                      │
│                   │                                                      │
│              5 ── ┤ ── Hybrid Ensemble ★                                │
│                   │   QLoRA LLM ●                                        │
│              4 ── ┤ ── RAG ◆                                            │
│                   │   CrossAttention ▲                                   │
│              3 ── ┤ ── PhoBERT ■                                        │
│                   │                                                      │
│ Tốc độ ─────┼────┼────┼────┼────┼──── Small Data                       │
│              5    4    3    2    1                                        │
│                   │                                                      │
│              3 ── ┤                                                      │
│              4 ── ┤                                                      │
│              5 ── ┤                                                      │
│                   ▼                                                      │
│              Interpretability                                            │
│                                                                          │
│  ★ Hybrid:  Chất lượng=5, Tốc độ=4, SmallData=5, Interpret=3           │
│  ● QLoRA:   Chất lượng=5, Tốc độ=2, SmallData=5, Interpret=4           │
│  ◆ RAG:     Chất lượng=4, Tốc độ=2, SmallData=4, Interpret=5           │
│  ▲ Cross:   Chất lượng=3, Tốc độ=4, SmallData=3, Interpret=4           │
│  ■ PhoBERT: Chất lượng=2, Tốc độ=5, SmallData=3, Interpret=2           │
└──────────────────────────────────────────────────────────────────────────┘
```

### 13.3 Flowchart lựa chọn phương pháp

```
                          ┌──────────────────────┐
                          │  BÀI TOÁN CỦA BẠN    │
                          │  Multi-label Dialogue │
                          └──────────┬───────────┘
                                     │
                          ┌──────────▼───────────┐
                          │ Dữ liệu bao nhiêu?   │
                          └──────────┬───────────┘
                                     │
                    ┌────────────────┼────────────────┐
                    │                │                │
                    ▼                ▼                ▼
            ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
            │  < 500       │ │  500 - 5000  │ │  > 5000      │
            │  samples     │ │  samples     │ │  samples     │
            └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
                   │                │                │
                   ▼                ▼                ▼
         ┌─────────────────┐  ┌──────────┐  ┌──────────────────┐
         │ Cần LLM-based   │  │ QLoRA    │  │ PhoBERT + Cross  │
         │ approaches      │  │ hoặc     │  │ Attention hoặc   │
         │                 │  │ RAG      │  │ DialogueGCN      │
         └────────┬────────┘  └──────────┘  └──────────────────┘
                  │
       ┌──────────▼──────────┐
       │  Yêu cầu chất lượng │
       └──────────┬──────────┘
                  │
     ┌────────────┼────────────┐
     │            │            │
     ▼            ▼            ▼
┌─────────┐ ┌─────────┐ ┌─────────┐
│ CAO NHẤT│ │ CAO     │ │ VỪA    │
│ F1>0.90 │ │ F1>0.85 │ │ F1>0.80│
└────┬────┘ └────┬────┘ └────┬────┘
     │           │           │
     ▼           ▼           ▼
┌─────────┐ ┌─────────┐ ┌─────────┐
│ Hybrid  │ │ QLoRA   │ │PhoBERT  │
│Ensemble │ │ LLM     │ │Baseline │
│         │ │ hoặc    │ │+ Focal  │
│F1: 0.95 │ │ RAG+LLM │ │  Loss   │
│Cost:$$$ │ │F1: 0.90 │ │F1: 0.80 │
└─────────┘ │Cost: $$ │ │Cost: $  │
            └─────────┘ └─────────┘
```

### 13.4 Khuyến nghị cho VNPT Use Case (CẬP NHẬT)

#### Đặc điểm cụ thể:
- **1000 samples** (small-medium data)
- **21 labels** tiếng Việt
- **Multi-turn dialogue** (3-8 turns)
- Yêu cầu: **Chất lượng cao nhất**

#### Phương án đề xuất (xếp theo thứ tự ưu tiên):

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    TOP 5 PHƯƠNG ÁN CHO VNPT (1000 samples)              │
│                                                                          │
│  #1  ViDeBERTa + LAHA + LLM-as-Judge (HYBRID MỚI)         ★★★★★       │
│  ├── ViDeBERTa encode (nhẹ, nhanh, tốt cho Vietnamese)                  │
│  ├── LAHA word-label attention → confident predictions                   │
│  ├── Uncertain cases → LLM-as-Judge 21 câu Yes/No                      │
│  ├── F1: 0.92-0.95 | Cost: $$ | Speaker-aware ✅                       │
│  └── → TỐT NHẤT: kết hợp ưu điểm của 3 phương pháp mới               │
│                                                                          │
│  #2  LLM-as-Judge Decomposed (ZERO-SHOT)                   ★★★★☆       │
│  ├── 21 câu hỏi Yes/No cho mỗi conversation                            │
│  ├── Không cần training, zero-shot ready                                │
│  ├── Speaker-aware qua prompt instruction                                │
│  ├── F1: 0.90-0.94 | Cost: $$$ | Parse error ~0%                       │
│  └── → TỐT NHẤT khi không muốn train model                            │
│                                                                          │
│  #3  QLoRA Qwen 2.5-7B + CoT (OFFLINE LLM)                ★★★★☆       │
│  ├── Fine-tune 1 lần trên 1000 samples                                  │
│  ├── Chain-of-Thought reasoning                                          │
│  ├── Inference offline, không cần API                                    │
│  ├── F1: 0.88-0.92 | Cost: $$ (1 lần) | VRAM 8GB                      │
│  └── → TỐT NHẤT khi cần offline + chất lượng cao                       │
│                                                                          │
│  #4  SetFit multilingual (FASTEST)                          ★★★☆☆       │
│  ├── Train 30 giây, VRAM 2GB                                            │
│  ├── Few-shot native, multi-label native                                 │
│  ├── F1: 0.83-0.88 | Cost: $ | Inference: ~50ms                        │
│  └── → TỐT NHẤT khi cần deploy nhanh, nhẹ                              │
│                                                                          │
│  #5  ViDeBERTa + Focal Loss (SIMPLEST)                     ★★★☆☆       │
│  ├── Drop-in thay PhoBERT, nhẹ hơn 4x                                  │
│  ├── Focal Loss xử lý class imbalance                                   │
│  ├── F1: 0.84-0.88 | Cost: $ | VRAM 2GB | 30ms inference               │
│  └── → TỐT NHẤT khi cần baseline mạnh, đơn giản                        │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

#### So sánh trực quan theo nhu cầu:

| Nhu cầu | Phương án đề xuất | F1 | Chi phí |
|---------|-------------------|-----|---------|
| Chất lượng **cao nhất** | #1 ViDeBERTa+LAHA+LLM-Judge | 0.92-0.95 | $$ |
| Chất lượng cao, **không training** | #2 LLM-as-Judge | 0.90-0.94 | $$$ |
| Chất lượng cao, **offline** | #3 QLoRA Qwen | 0.88-0.92 | $$ |
| **Nhanh nhất**, nhẹ nhất | #4 SetFit | 0.83-0.88 | $ |
| **Đơn giản** nhất | #5 ViDeBERTa+Focal | 0.84-0.88 | $ |

---

## PHỤ LỤC

### A. Metrics cho Multi-Label

```python
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    hamming_loss, jaccard_score
)

def evaluate_multilabel(y_true, y_pred):
    """
    Đánh giá đầy đủ cho multi-label

    Các metrics quan trọng:
    - F1 Micro: Tính trên tất cả labels, phù hợp khi labels balanced
    - F1 Macro: Trung bình F1 của từng label, quan tâm labels hiếm
    - F1 Samples: Trung bình F1 của từng sample
    - Hamming Loss: Tỷ lệ labels sai (càng thấp càng tốt)
    - Exact Match: Tỷ lệ predict ĐÚNG HOÀN TOÀN (tất cả 21 labels)
    """
    metrics = {
        # F1 Scores
        "f1_micro": f1_score(y_true, y_pred, average='micro'),
        "f1_macro": f1_score(y_true, y_pred, average='macro'),
        "f1_weighted": f1_score(y_true, y_pred, average='weighted'),
        "f1_samples": f1_score(y_true, y_pred, average='samples'),

        # Precision/Recall
        "precision_micro": precision_score(y_true, y_pred, average='micro'),
        "recall_micro": recall_score(y_true, y_pred, average='micro'),

        # Other metrics
        "hamming_loss": hamming_loss(y_true, y_pred),
        "jaccard_micro": jaccard_score(y_true, y_pred, average='micro'),

        # Exact match ratio
        "exact_match": (y_true == y_pred).all(axis=1).mean()
    }

    return metrics
```

**Giải thích metrics:**

```
Ví dụ:
Ground truth: [1, 0, 0, 1, 1, 0, ...]  (labels: CLDV, Cước, Báo hỏng)
Prediction:   [1, 0, 0, 1, 0, 0, ...]  (labels: CLDV, Cước)
                                    ↑
                                    Miss "Báo hỏng"

Per-sample:
- Precision = 2/2 = 1.0 (tất cả labels predict đều đúng)
- Recall = 2/3 = 0.67 (chỉ tìm được 2/3 labels)
- F1 = 2 * (1.0 * 0.67) / (1.0 + 0.67) = 0.80

Hamming Loss = 1/21 = 0.048 (chỉ sai 1 bit trong 21 labels)
Exact Match = 0 (vì không đúng hoàn toàn)
```

### B. Loss Functions cho Multi-Label

```python
# 1. BCE Loss (Baseline)
criterion = nn.BCEWithLogitsLoss()
# Đơn giản, mỗi label là binary classification độc lập

# 2. Focal Loss (Class Imbalance)
criterion = FocalLoss(alpha=0.25, gamma=2.0)
# Giảm weight easy examples, tập trung hard examples

# 3. Asymmetric Loss (Multi-label Imbalance)
criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)
# Xử lý tốt positive/negative imbalance

# 4. Label Smoothing BCE
criterion = LabelSmoothingBCE(smoothing=0.1)
# Tránh overconfident predictions
```

### C. Cài đặt môi trường

```bash
# PyTorch + CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Transformers + NLP
pip install transformers datasets accelerate sentencepiece

# QLoRA
pip install bitsandbytes peft trl

# Graph Neural Networks (cho DialogueGCN)
pip install torch_geometric

# RAG
pip install faiss-cpu sentence-transformers chromadb

# Mamba SSM
pip install mamba-ssm causal-conv1d

# Metrics + Stratification
pip install scikit-learn iterstrat

# Visualization
pip install matplotlib seaborn

# Optional: Vietnamese NLP
pip install underthesea vncorenlp
```

### D. Tham khảo

1. **PhoBERT** - Nguyen & Tuan Nguyen (2020). "PhoBERT: Pre-trained language models for Vietnamese"
2. **QLoRA** - Dettmers et al. (2023). "QLoRA: Efficient Finetuning of Quantized Language Models"
3. **Mamba** - Gu & Dao (2024). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
4. **DialogueGCN** - Ghosal et al. (2019). "DialogueGCN: A GNN for Emotion Recognition in Conversation"
5. **Focal Loss** - Lin et al. (2017). "Focal Loss for Dense Object Detection"
6. **Asymmetric Loss** - Ridnik et al. (2021). "ASL: Asymmetric Loss for Multi-Label Classification"
7. **SupCon** - Khosla et al. (2020). "Supervised Contrastive Learning"
8. **RAG** - Lewis et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP"
9. **MoE** - Fedus et al. (2022). "Switch Transformers: Scaling to Trillion Parameter Models"
10. **Chain-of-Thought** - Wei et al. (2022). "Chain-of-Thought Prompting Elicits Reasoning in LLMs"

---

*Tài liệu chi tiết các phương pháp multi-label dialogue classification cho hội thoại VNPT.*
*Tổng cộng: 10 phương pháp, từ baseline đến SOTA 2024-2025.*
*Cập nhật: 02/02/2026*
