# VNPT Conversation Topic Classifier

Hệ thống phân loại chủ đề hội thoại đa nhãn (multi-label) cho VNPT customer service sử dụng Hierarchical Dialogue Classifier với Halong Embedding (SOTA Vietnamese 2024-2025).

## Kiến trúc

### Hierarchical Dialogue Classifier

```
Input: Conversation (multiple turns)
    ↓
[Utterance Encoder] - Halong Embedding
    ↓
[Conversation Encoder] - Bidirectional GRU
    ↓
[Multi-Head Attention]
    ↓
[Classifier Head] - Multi-label (12 topics)
    ↓
Output: Topic probabilities
```

### Đặc điểm chính

- **Hierarchical Architecture**: 2-level encoding (utterance → conversation)
- **Vietnamese SOTA Model**: Halong Embedding (hiieu/halong_embedding) - 2024-2025
- **Multi-label Classification**: Một hội thoại có thể chứa nhiều chủ đề
- **Imbalanced Data Handling**: Focal Loss + Class Weighting
- **Context-aware**: Sử dụng toàn bộ context hội thoại, không chỉ câu USER

## 12 Topics

0. Khách hàng tra cứu thông tin thẻ cào
1. Khách hàng tra cứu thông tin sản phẩm dịch vụ (gộp SPDV thuê bao + SPDV chung)
2. Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước
3. Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới
4. Khách hàng có nhu cầu gia hạn
5. Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ
6. Khách hàng có nhu cầu khôi phục dịch vụ
7. Khách hàng phản ánh về chất lượng phục vụ
8. Khách hàng yêu cầu hỗ trợ kỹ thuật
9. Khách hàng phản ánh về chất lượng dịch vụ và chất lượng mạng (gộp CL dịch vụ + CL mạng)
10. Khách hàng phản ánh về cước
11. Khách hàng báo hỏng dịch vụ

## Cài đặt

```bash
# Clone repository
git clone <repo-url>
cd Classifier_topic

# Tạo virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

## Chuẩn bị dữ liệu

### 1. Tạo dữ liệu synthetic

```bash
# Tạo 10,080 conversations với 159 writing styles
python generate_synthetic_data.py
```

Dữ liệu sẽ được tạo ở `synthetic_data.json` với 159 phong cách viết bao phủ:
- Demographics (Gen Z, Millennials, middle-aged, elderly)
- Emotions (angry, urgent, polite, frustrated)
- Channels (chat, SMS, Facebook, email, voice-to-text)
- Noise patterns (typos, autocorrect, drunk, children)
- Regional dialects và occupations

### 2. Định dạng dữ liệu

Dữ liệu đầu vào có thể ở 2 format:

**Format 1: JSON với turns**
```json
[
  {
    "conversation_id": "conv_001",
    "turns": [
      {"role": "USER", "text": "Chào anh, em muốn hỏi về hóa đơn"},
      {"role": "AGENT", "text": "Chào chị, anh sẽ hỗ trợ ngay"},
      {"role": "USER", "text": "Hóa đơn tháng này sao cao quá?"}
    ],
    "labels": [
      "Khách hàng phản ánh về hóa đơn",
      "Khách hàng phản ánh về cước"
    ]
  }
]
```

**Format 2: VNPT format (raw text)**
```
[0]USER: Chào anh, em muốn hỏi về hóa đơn
[1]AGENT: Chào chị, anh sẽ hỗ trợ ngay
[2]USER: Hóa đơn tháng này sao cao quá?
```

## Training

```bash
# Train model với default config
python train.py
```

Training config trong `config.py`:
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 10 (với early stopping)
- Focal Loss gamma: 2.0
- Gradient accumulation: 2 steps

Model checkpoints sẽ được lưu ở `models/`:
- `best_model.pt` - Model với F1 score cao nhất
- `checkpoint_epoch_N.pt` - Checkpoint mỗi epoch

### Monitoring training

```python
# Load training history
import json
with open('models/training_history.json') as f:
    history = json.load(f)

print(f"Best F1: {history['best_val_f1']:.4f}")
print(f"Final train loss: {history['train_losses'][-1]:.4f}")
```

## Inference

### Python API

```python
from inference import TopicClassifier

# Initialize classifier
classifier = TopicClassifier(model_path="models/best_model.pt")

# Predict từ list of strings
conversation = [
    "Chào anh, em muốn hỏi về hóa đơn",
    "Hóa đơn tháng này sao cao quá?",
    "Tháng trước chỉ có 100,000đ thôi"
]

result = classifier.predict_conversation(conversation)
print(f"Topics: {result['topics']}")
print(f"Scores: {result['scores']}")

# Output:
# Topics: ['Khách hàng phản ánh về hóa đơn', 'Khách hàng phản ánh về cước']
# Scores: [0.85, 0.72]
```

### Predict từ VNPT format

```python
vnpt_conversation = """[0]USER: Mạng nhà em bị chậm lắm
[1]AGENT: Chị có thể mô tả cụ thể không?
[2]USER: Từ sáng nay, vào web gì cũng loading mãi"""

result = classifier.predict_conversation(vnpt_conversation)
```

### Batch prediction

```python
conversations = [conversation1, conversation2, conversation3]
results = classifier.predict_batch(conversations, batch_size=32)

for i, result in enumerate(results):
    print(f"Conversation {i+1}: {result['num_topics']} topics")
```

### Detailed explanation

```python
explanation = classifier.explain_prediction(conversation, top_k=5)

for pred in explanation["predictions"]:
    print(f"{pred['topic']}: {pred['confidence']} {'✓' if pred['threshold_met'] else '✗'}")
```

### Predict từ JSON file

```python
from inference import predict_from_json

results = predict_from_json(
    json_path="data/test_conversations.json",
    model_path="models/best_model.pt",
    output_path="predictions.json"
)
```

## Evaluation

```python
from train import Trainer, ConversationDataset
from data_preprocessing import load_processed_dataset

# Load test data
test_df = load_processed_dataset("data/test.pkl")
test_dataset = ConversationDataset(test_df)

# Evaluate
trainer = Trainer(model, train_loader=None, val_loader=test_loader, device=device)
metrics = trainer.evaluate(test_loader)

print(f"F1 (micro): {metrics['f1_micro']:.4f}")
print(f"F1 (macro): {metrics['f1_macro']:.4f}")
print(f"Precision: {metrics['precision_micro']:.4f}")
print(f"Recall: {metrics['recall_micro']:.4f}")
print(f"Hamming Loss: {metrics['hamming_loss']:.4f}")
```

## Configuration

Tất cả config trong `config.py`:

### Model Config
```python
MODEL_CONFIG = {
    "utterance_encoder": "hiieu/halong_embedding",  # Vietnamese SOTA
    "conversation_hidden_size": 256,
    "conversation_num_layers": 2,
    "conversation_bidirectional": True,
    "attention_num_heads": 8,
    "num_labels": 21,
}
```

### Training Config
```python
TRAINING_CONFIG = {
    "batch_size": 16,
    "learning_rate": 2e-5,
    "num_epochs": 10,
    "focal_loss_gamma": 2.0,  # For imbalanced data
    "patience": 3,  # Early stopping
}
```

### Inference Config
```python
INFERENCE_CONFIG = {
    "threshold": 0.3,  # Confidence threshold
    "top_k": 5,  # Max topics to return
}
```

## File Structure

```
Classifier_topic/
├── config.py                    # All configurations
├── data_preprocessing.py        # Data preprocessing pipeline
├── model.py                     # Hierarchical Dialogue Classifier
├── train.py                     # Training script
├── inference.py                 # Inference API
├── generate_synthetic_data.py   # Synthetic data generation (159 styles)
├── requirements.txt             # Dependencies
├── README.md                    # This file
├── data/
│   ├── train.pkl               # Processed training data
│   ├── val.pkl                 # Processed validation data
│   └── test.pkl                # Processed test data
├── models/
│   ├── best_model.pt           # Best model checkpoint
│   ├── checkpoint_epoch_N.pt   # Epoch checkpoints
│   └── training_history.json   # Training metrics
└── examples.json               # Example conversations
```

## Metrics

Multi-label classification metrics:

- **F1 (micro)**: Aggregate F1 score across all samples and labels
- **F1 (macro)**: Average F1 score across labels
- **F1 (samples)**: Average F1 score per sample
- **Precision/Recall**: Both micro and macro averaged
- **Hamming Loss**: Fraction of wrong labels
- **Jaccard Score**: Intersection over union for label sets

## Tips for Production

### 1. Threshold tuning
```python
# Thử các threshold khác nhau
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
for threshold in thresholds:
    result = classifier.predict_conversation(conversation, threshold=threshold)
    print(f"Threshold {threshold}: {len(result['topics'])} topics")
```

### 2. Batch processing cho performance
```python
# Process 1000 conversations in batches
results = classifier.predict_batch(
    conversations,
    batch_size=32  # Adjust based on GPU memory
)
```

### 3. Model ensemble
```python
# Combine predictions from multiple checkpoints
models = [
    TopicClassifier("models/best_model.pt"),
    TopicClassifier("models/checkpoint_epoch_8.pt"),
]

# Average probabilities
all_probs = []
for model in models:
    result = model.predict_conversation(conversation, return_all_scores=True)
    all_probs.append(result['all_scores'])

# Ensemble averaging
```

## Troubleshooting

### OOM (Out of Memory) errors
```python
# Reduce batch size in config.py
TRAINING_CONFIG["batch_size"] = 8
INFERENCE_CONFIG["batch_size"] = 16

# Or use gradient accumulation
TRAINING_CONFIG["gradient_accumulation_steps"] = 4
```

### Low F1 scores
- Increase training data (generate more synthetic conversations)
- Adjust focal loss gamma for class imbalance
- Tune learning rate and warmup steps
- Try different thresholds for inference

### Slow inference
- Use batch prediction instead of single predictions
- Use CPU for small batches, GPU for large batches
- Cache model in memory (don't reload for each prediction)

## Next Steps

1. **Tạo synthetic data**: `python generate_synthetic_data.py`
2. **Train model**: `python train.py`
3. **Test inference**: `python inference.py`
4. **Evaluate on test set**
5. **Deploy to production**

## References

- Halong Embedding: https://huggingface.co/hiieu/halong_embedding
- Hierarchical Dialogue Encoding: [Yang et al., 2016]
- Focal Loss: [Lin et al., 2017]

## License

VNPT Internal Use Only
