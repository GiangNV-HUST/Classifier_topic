# Phương Pháp SOTA 2025 Cho Phân Loại Hội Thoại

## Tổng Quan

Dựa trên nghiên cứu mới nhất (2025), đây là các phương pháp tiên tiến nhất cho bài toán phân loại hội thoại đa nhãn.

---

## 1. LLM-based Approaches với Efficient Fine-tuning

### 1.1 LoRA/QLoRA Fine-tuning

**Paper**: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023, still SOTA in 2025)

**Ý tưởng chính**:
- Fine-tune LLMs lớn (7B-13B parameters) với minimal GPU memory
- Chỉ train một số adapter weights nhỏ (~1% model size)
- Quantize base model xuống 4-bit để tiết kiệm memory

**Kiến trúc**:
```
                    ┌──────────────────────────┐
                    │   Classification Head   │
                    │        (21 topics)       │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │   Vietnamese LLM         │
                    │   (Qwen 2.5 / PhoGPT)    │
                    │                          │
                    │   ┌──────────────────┐   │
                    │   │  LoRA Adapters   │   │ ← Only train these
                    │   │  (rank=16-64)    │   │    (~10M params)
                    │   └──────────────────┘   │
                    │                          │
                    │   Base Model (7B params) │ ← Frozen (4-bit)
                    └──────────────────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │   Full Conversation      │
                    │   [USER]...[AGENT]...    │
                    └──────────────────────────┘
```

**Implementation**:
```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

# QLoRA config: 4-bit quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load base LLM
base_model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-7B",  # Hoặc "vinai/PhoGPT-7B5"
    quantization_config=bnb_config,
    device_map="auto",
    num_labels=21,
    problem_type="multi_label_classification"
)

# LoRA config
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,  # Rank (16-64 recommended)
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # All attention
    bias="none",
)

# Apply LoRA
model = get_peft_model(base_model, lora_config)

print(f"Trainable params: {model.print_trainable_parameters()}")
# Output: trainable params: 10.5M || all params: 7.2B || trainable%: 0.14%
```

**Ưu điểm**:
- ✅ Tiết kiệm memory: 7B model chỉ cần ~12GB GPU (thay vì 28GB)
- ✅ Training nhanh: Chỉ train 0.14% parameters
- ✅ Performance cao: Comparable với full fine-tuning
- ✅ Vietnamese LLMs hiểu context rất tốt

**Nhược điểm**:
- ❌ Inference chậm hơn (7B model vs 400M)
- ❌ Cần GPU để inference (không chạy được CPU hiệu quả)

**Khi nào dùng**:
- Có GPU với ≥12GB VRAM
- Cần accuracy cao nhất
- Có thể chấp nhận latency cao hơn

---

## 2. Mamba State Space Models

**Paper**: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023)

**Ý tưởng chính**:
- Alternative cho Transformer: O(n) complexity thay vì O(n²)
- Selective State Space: Parameters phụ thuộc vào input
- Xử lý long sequences hiệu quả hơn Transformer

**Kiến trúc**:
```
Input: Conversation (multi-turn)
    │
    ▼
┌───────────────────────────────────────┐
│   Mamba Blocks (stacked)              │
│                                       │
│   ┌─────────────────────────────┐    │
│   │  Selective SSM Layer        │    │
│   │  (input-dependent params)   │    │
│   └──────────┬──────────────────┘    │
│              │                        │
│   ┌──────────▼──────────────────┐    │
│   │  Convolution Layer          │    │
│   └──────────┬──────────────────┘    │
│              │                        │
│   ┌──────────▼──────────────────┐    │
│   │  SiLU Activation            │    │
│   └──────────┬──────────────────┘    │
│              │                        │
│   (repeat 24-48 layers)               │
└───────────────┬───────────────────────┘
                │
    ┌───────────▼───────────┐
    │  Classification Head   │
    │     (21 topics)        │
    └────────────────────────┘
```

**Selective State Space**:
```python
# Core innovation: Parameters depend on input

class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state):
        super().__init__()
        # Projection to get input-dependent parameters
        self.x_proj = nn.Linear(d_model, d_state * 3)  # B, C, Δ

        # Static parameters
        self.A = nn.Parameter(torch.randn(d_state, d_state))

    def forward(self, x):
        # x shape: (batch, seq_len, d_model)

        # Compute input-dependent parameters
        x_proj = self.x_proj(x)  # (batch, seq_len, d_state*3)
        B, C, Delta = torch.split(x_proj, self.d_state, dim=-1)

        # Selective scan: State depends on input
        h = torch.zeros(batch_size, self.d_state)
        outputs = []

        for t in range(seq_len):
            # Discretize (input-dependent!)
            A_bar = torch.exp(Delta[t] * self.A)
            B_bar = Delta[t] * B[t]

            # Update state
            h = A_bar @ h + B_bar * x[t]

            # Output
            y = C[t] @ h
            outputs.append(y)

        return torch.stack(outputs, dim=1)
```

**Implementation với Hugging Face**:
```python
from transformers import MambaForSequenceClassification

model = MambaForSequenceClassification.from_pretrained(
    "state-spaces/mamba-2.8b",
    num_labels=21,
    problem_type="multi_label_classification"
)

# Fine-tune on Vietnamese conversations
# Mamba xử lý long context tốt hơn Transformer
```

**Performance so với Transformer**:
```
Sequence Length:  1K      5K      10K     50K
─────────────────────────────────────────────
Transformer:      Fast    Slow    OOM     OOM
Mamba:           Fast    Fast    Fast    Fast

Throughput: Mamba 5x faster than Transformer
Memory: Mamba linear, Transformer quadratic
```

**Ưu điểm**:
- ✅ Linear complexity: Xử lý long conversations tốt
- ✅ Fast inference: 5x throughput của Transformer
- ✅ Smaller memory footprint
- ✅ State-of-the-art on long-range tasks

**Nhược điểm**:
- ❌ Mới, ít pretrained models cho Vietnamese
- ❌ Community support nhỏ hơn Transformer
- ❌ Một số tasks vẫn thua Transformer

**Khi nào dùng**:
- Conversations rất dài (>1000 turns)
- Cần real-time inference
- Limited GPU memory

---

## 3. Mixture of Experts (MoE)

**Paper**: [A Comprehensive Survey of Mixture-of-Experts](https://arxiv.org/abs/2503.07137) (2025)

**Ý tưởng chính**:
- Chia model thành nhiều "experts"
- Mỗi input chỉ activate một subset experts (sparse)
- Mỗi expert specialize cho một nhóm topics

**Kiến trúc**:
```
                    ┌──────────────────────────────────┐
Input Conversation  │         Router Network           │
                    │   (Học xem dùng expert nào)      │
                    └────────┬─────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
    ┌────────┐          ┌────────┐          ┌────────┐
    │Expert 1│          │Expert 2│    ...   │Expert 8│
    │Billing │          │Network │          │Service │
    │Topics  │          │Topics  │          │Topics  │
    └────┬───┘          └────┬───┘          └────┬───┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             │
                    ┌────────▼─────────┐
                    │  Weighted Sum    │
                    │  (Sparse: Top-2) │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Classification  │
                    │   (21 topics)    │
                    └──────────────────┘
```

**Router Mechanism**:
```python
class MoEClassifier(nn.Module):
    def __init__(self, num_experts=8, num_labels=21, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # Router: Học xem input nên đi expert nào
        self.router = nn.Linear(hidden_size, num_experts)

        # Experts: Mỗi expert là một classifier
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, 512),
                nn.ReLU(),
                nn.Linear(512, num_labels)
            )
            for _ in range(num_experts)
        ])

    def forward(self, hidden_states):
        # hidden_states: (batch, hidden_size)
        batch_size = hidden_states.size(0)

        # Router scores
        router_logits = self.router(hidden_states)  # (batch, num_experts)
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-k routing (sparse activation)
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # top_k_indices: (batch, top_k) - Chỉ dùng 2/8 experts

        # Normalize top-k probabilities
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        # Expert outputs
        expert_outputs = torch.zeros(batch_size, num_labels).to(hidden_states.device)

        for i in range(batch_size):
            for j in range(self.top_k):
                expert_idx = top_k_indices[i, j]
                weight = top_k_probs[i, j]

                # Forward qua expert được chọn
                output = self.experts[expert_idx](hidden_states[i])
                expert_outputs[i] += weight * output

        return expert_outputs
```

**Load Balancing Loss**:
```python
# Auxiliary loss để đảm bảo all experts được dùng
def load_balancing_loss(router_probs, selected_experts):
    """
    Prevent expert collapse: Một expert bị ignore hoàn toàn
    """
    # Fraction of tokens sent to each expert
    f = router_probs.mean(dim=0)  # (num_experts,)

    # Uniform distribution target
    target = torch.ones_like(f) / num_experts

    # L2 loss
    loss = ((f - target) ** 2).sum()

    return loss

# Total loss
total_loss = classification_loss + 0.01 * load_balancing_loss
```

**Expert Specialization** (ví dụ):
```
Expert 1: Billing topics (Hóa đơn, Cước)
Expert 2: Network quality (Mạng chậm, Lỗi kết nối)
Expert 3: Service registration (Đăng ký, Gia hạn)
Expert 4: Complaints (Phản ánh chất lượng)
Expert 5: Technical support (Hỗ trợ kỹ thuật)
Expert 6: Account management (Thay đổi thông tin)
Expert 7: Service cancellation (Hủy, Cắt)
Expert 8: General inquiries (Tra cứu chung)

Router học cách:
- Conversation về billing → Expert 1
- Conversation về network → Expert 2
- Mixed conversation → Expert 1 + Expert 2 (top-2)
```

**Ưu điểm**:
- ✅ Scalable: Thêm experts dễ dàng
- ✅ Specialization: Mỗi expert focus vào subset topics
- ✅ Efficient: Chỉ compute 2/8 experts (sparse)
- ✅ Better performance on imbalanced data

**Nhược điểm**:
- ❌ Training phức tạp (expert collapse, load balancing)
- ❌ Inference infrastructure phức tạp
- ❌ Cần nhiều data để mỗi expert học tốt

**Khi nào dùng**:
- Data lớn (>100K conversations)
- Topics có distribution rất imbalanced
- Cần scalability (dễ thêm topics mới)

---

## 4. Retrieval-Augmented Generation (RAG) for Classification

**Papers**:
- [RAG Survey 2025](https://arxiv.org/abs/2506.00054)
- [Adaptive RAG](https://link.springer.com/article/10.1007/s12599-025-00945-3)

**Ý tưởng chính**:
- Retrieve ví dụ conversations tương tự từ database
- Sử dụng retrieved examples để enhance classification
- LLM classify dựa trên examples (in-context learning)

**Kiến trúc**:
```
New Conversation
    │
    ▼
┌───────────────────────────────────────┐
│  Embedding Model                      │
│  (Encode conversation → vector)       │
└───────────┬───────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  Vector Database (FAISS/Chroma)       │
│  - 100K labeled conversations         │
│  - Pre-encoded embeddings             │
└───────────┬───────────────────────────┘
            │
            ▼ Similarity Search (Top-K)
┌───────────────────────────────────────┐
│  Retrieved Examples (K=5)             │
│                                       │
│  1. Conv: "Hóa đơn cao..."            │
│     Labels: [Billing, Fee]            │
│                                       │
│  2. Conv: "Tháng trước..."            │
│     Labels: [Billing]                 │
│  ...                                  │
└───────────┬───────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  Prompt Construction                  │
│                                       │
│  "Given these examples:               │
│   Example 1: [conv] → [labels]        │
│   Example 2: [conv] → [labels]        │
│   ...                                 │
│                                       │
│   Classify this new conversation:     │
│   [new_conv]"                         │
└───────────┬───────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│  LLM (GPT-4 / Claude / Qwen)          │
│  Few-shot in-context learning         │
└───────────┬───────────────────────────┘
            │
            ▼
    Predicted Topics
```

**Implementation**:
```python
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

class RAGClassifier:
    def __init__(self, conversation_db_path):
        # Embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="hiieu/halong_embedding"
        )

        # Load vector database
        self.vectorstore = FAISS.load_local(
            conversation_db_path,
            self.embeddings
        )

        # LLM
        self.llm = OpenAI(model="gpt-4o")

    def classify(self, conversation, k=5):
        # 1. Retrieve similar conversations
        docs = self.vectorstore.similarity_search(
            conversation,
            k=k
        )

        # 2. Construct prompt with examples
        examples = []
        for doc in docs:
            examples.append(f"""
Conversation: {doc.page_content}
Topics: {', '.join(doc.metadata['topics'])}
            """)

        prompt = f"""
You are a conversation classifier for VNPT customer service.

Here are some example conversations and their topics:

{chr(10).join(examples)}

Now classify this new conversation:
Conversation: {conversation}

Output the relevant topics from this list:
{TOPICS}

Return JSON format: {{"topics": ["topic1", "topic2", ...]}}
"""

        # 3. LLM classify
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )

        result = json.loads(response.choices[0].message.content)
        return result["topics"]
```

**Adaptive RAG** (2025):
```python
class AdaptiveRAGClassifier:
    """
    Quyết định khi nào cần retrieve dựa trên query complexity
    """

    def __init__(self):
        self.complexity_classifier = ... # Tiny model đánh giá độ khó
        self.retriever = ...
        self.llm = ...

    def classify(self, conversation):
        # 1. Đánh giá complexity
        complexity = self.complexity_classifier(conversation)
        # complexity ∈ {simple, medium, hard}

        if complexity == "simple":
            # Dùng zero-shot (không retrieve)
            k = 0
        elif complexity == "medium":
            # Retrieve ít examples
            k = 3
        else:  # hard
            # Retrieve nhiều examples
            k = 10

        # 2. Retrieve (nếu cần)
        if k > 0:
            examples = self.retriever.search(conversation, k)
        else:
            examples = []

        # 3. Classify với LLM
        return self.llm_classify(conversation, examples)
```

**Ưu điểm**:
- ✅ No training needed: Chỉ cần labeled data trong DB
- ✅ Easy to update: Thêm examples mới vào DB
- ✅ Explainable: Có thể show retrieved examples
- ✅ Works với ít data

**Nhược điểm**:
- ❌ Expensive inference: LLM API costs
- ❌ Latency cao: Retrieval + LLM call
- ❌ Cần maintain vector DB
- ❌ Phụ thuộc vào quality của examples

**Khi nào dùng**:
- Ít labeled data (<1000 conversations)
- Cần deploy nhanh (no training)
- Budget cho LLM API
- Cần explainability

---

## 5. Chain-of-Thought Reasoning cho Classification

**Paper**: [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903) (2022, refined in 2025)

**Ý tưởng chính**:
- LLM giải thích reasoning trước khi classify
- Multi-step reasoning: Phân tích conversation → Identify intents → Classify
- Tăng accuracy bằng cách explicit reasoning

**Prompt Structure**:
```
System: You are a VNPT conversation classifier. Think step-by-step.

User: Classify this conversation:

[0] USER: Chào anh, em muốn hỏi về hóa đơn tháng này
[1] AGENT: Chào chị, anh sẽ kiểm tra
[2] USER: Sao tháng này cao hơn tháng trước nhiều vậy anh?
[3] AGENT: Để anh xem chi tiết cước
[4] USER: Tháng trước chỉ 100k, tháng này 300k