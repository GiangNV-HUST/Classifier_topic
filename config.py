"""
Configuration for VNPT Topic Classifier
Architecture: PhoBERT + Classification Head

Author: VNPT AI Team
Date: 2026-02
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional


# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"

# Create directories if not exist
CHECKPOINT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)


# =============================================================================
# 14 TOPICS (Labels) - Các nhãn có >500 samples trong DataClean_Combined_FINAL.xlsx
# Không gộp nhãn - mỗi nhãn giữ nguyên tên gốc trong dataset
#
# Sample counts (from DataClean_Combined_FINAL.xlsx):
#   SPDV thuê bao: 928  | SPDV chung: 881    | Thay đổi TT: 918
#   Gia hạn: 925        | Hỗ trợ KT: 839     | CL dịch vụ: 768
#   Thẻ cào: 767        | Đăng ký mới: 754   | Cước: 732
#   CL phục vụ: 693     | Cắt hủy: 682       | Khôi phục: 634
#   Báo hỏng: 592       | CL mạng: 524
# =============================================================================
TOPICS = [
    "Khách hàng tra cứu thông tin thẻ cào",                                                                    # 0  - Thẻ cào       (767)
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ chung",                                                     # 1  - SPDV chung    (881)
    "Khách hàng tra cứu thông tin sản phẩm dịch vụ liên quan đến thuê bao",                                    # 2  - SPDV thuê bao (928)
    "Khách hàng có nhu cầu Đăng ký gói cước, lắp đặt mới",                                                     # 3  - Đăng ký mới   (754)
    "Khách hàng có nhu cầu thay đổi thông tin khách hàng, thông tin thuê bao, thông tin gói cước",             # 4  - Thay đổi TT   (918)
    "Khách hàng có nhu cầu gia hạn",                                                                            # 5  - Gia hạn       (925)
    "Khách hàng có nhu cầu khôi phục dịch vụ",                                                                  # 6  - Khôi phục     (634)
    "Khách hàng có nhu cầu cắt hủy, thanh lý dịch vụ",                                                         # 7  - Cắt hủy       (682)
    "Khách hàng phản ánh về chất lượng phục vụ",                                                                # 8  - CL phục vụ    (693)
    "Khách hàng phản ánh về chất lượng dịch vụ",                                                                # 9  - CL dịch vụ    (768)
    "Khách hàng phản ánh về chất lượng mạng",                                                                   # 10 - CL mạng       (524)
    "Khách hàng phản ánh về cước",                                                                              # 11 - Cước          (732)
    "Khách hàng yêu cầu hỗ trợ kỹ thuật",                                                                      # 12 - Hỗ trợ KT    (839)
    "Khách hàng báo hỏng dịch vụ",                                                                              # 13 - Báo hỏng      (592)
]

# Short names for display
TOPIC_SHORT_NAMES = [
    "Thẻ cào",       # 0
    "SPDV chung",    # 1
    "SPDV thuê bao", # 2
    "Đăng ký mới",   # 3
    "Thay đổi TT",   # 4
    "Gia hạn",       # 5
    "Khôi phục",     # 6
    "Cắt hủy",       # 7
    "CL phục vụ",    # 8
    "CL dịch vụ",    # 9
    "CL mạng",       # 10
    "Cước",          # 11
    "Hỗ trợ KT",     # 12
    "Báo hỏng",      # 13
]

# Detailed descriptions for each topic (used for label embeddings initialization)
TOPIC_DESCRIPTIONS = [
    # 0 - Thẻ cào
    "Khách hàng tra cứu thẻ cào (thông tin thẻ, tình trạng nạp thẻ) hoặc khách hàng chỉ hỏi mã thẻ cào. "
    "Phản ánh thẻ không nạp được.",

    # 1 - SPDV chung
    "Khách hàng hỏi thông tin gói cước hoặc dịch vụ CHUNG, không gắn với thuê bao cụ thể. "
    "Tra cứu giá gói, tên gói, ưu đãi của gói, chính sách dịch vụ (BRCĐ, Di động, MyTV, chuyển vùng quốc tế). "
    "Hỏi về khuyến mãi, ngày vàng, điều kiện đăng ký dịch vụ mới. "
    "Phân biệt: nếu hỏi về gói/dịch vụ của thuê bao cụ thể ('của tôi', 'số tôi dùng') → nhãn SPDV thuê bao.",

    # 2 - SPDV thuê bao
    "Khách hàng hỏi thông tin GẮN VỚI THUÊ BAO CỤ THỂ của họ. "
    "Tra cứu gói cước đang sử dụng, ưu đãi còn lại, ngày hết hạn gói, số dư tài khoản. "
    "Kiểm tra lịch sử giao dịch, thông tin hợp đồng của thuê bao. "
    "Phân biệt: nếu hỏi thông tin chung về gói cước, không gắn thuê bao cụ thể → nhãn SPDV chung.",

    # 3 - Đăng ký mới
    "Khách hàng đăng ký LẦN ĐẦU gói cước hoặc dịch vụ chưa từng có. "
    "Yêu cầu lắp đặt mới dịch vụ VNPT (internet, MyTV, điện thoại cố định). "
    "Phân biệt: nếu gói đã tồn tại/hết hạn, muốn duy trì tiếp → nhãn Gia hạn.",

    # 4 - Thay đổi TT
    "Khách hàng yêu cầu thay đổi THÔNG TIN khách hàng/thuê bao: tên, địa chỉ, số điện thoại liên hệ, email. "
    "Thay đổi hình thức thanh toán (thu tại nhà, online), địa chỉ lắp đặt. "
    "Nhãn này chỉ dành cho thay đổi thông tin hành chính (tên, địa chỉ, thanh toán), không phải thay đổi sản phẩm.",

    # 5 - Gia hạn
    "Gói cước đã TỒN TẠI hoặc HẾT HẠN, khách hàng muốn DUY TRÌ TIẾP. "
    "Gia hạn gói cước di động trả trước (soda125, V30N), gia hạn cước BRCĐ/MyTV trả trước. "
    "Thanh toán gia hạn, kiểm tra nợ cước, gia hạn SmartCA, hóa đơn điện tử. "
    "Phân biệt: nếu đăng ký lần đầu, dịch vụ chưa từng có → nhãn Đăng ký mới.",

    # 6 - Khôi phục
    "Khách hàng muốn MỞ KHÓA dịch vụ đang bị tạm dừng hoặc tạm khóa. "
    "Khôi phục dịch vụ bị khóa do nợ cước, khóa theo yêu cầu. "
    "Phân biệt: nếu phản ánh cước bị trừ sai → nhãn Cước.",

    # 7 - Cắt hủy
    "Khách hàng hủy HẲN gói cước hoặc dịch vụ, không có ý định quay lại. "
    "Thanh lý hợp đồng, chuyển mạng giữ số (number portability). "
    "Phân biệt: nếu chỉ TẠM dừng có thời hạn, có ý quay lại → không thuộc nhãn này.",

    # 8 - CL phục vụ
    "Khách hàng không hài lòng về chất lượng phục vụ của nhân viên VNPT. "
    "Phản ánh điện thoại viên tổng đài thái độ kém, bị ngắt cuộc gọi khi đang nói chuyện. "
    "Phản ánh nhân viên kỹ thuật, kinh doanh địa bàn, giao dịch viên cửa hàng thái độ không tốt.",

    # 9 - CL dịch vụ
    "Chất lượng dịch vụ CỐ ĐỊNH bị kém: Internet BRCĐ chậm, MyTV nhòe/lag/mất kênh. "
    "Dịch vụ 1800/1900, siptrunk bị lỗi. "
    "Dịch vụ VẪN HOẠT ĐỘNG nhưng chất lượng không đạt. "
    "Phân biệt: nếu dịch vụ MẤT HOÀN TOÀN, modem hỏng → nhãn Báo hỏng. "
    "Nếu vấn đề mạng DI ĐỘNG (sóng, gọi, data 3G/4G/5G) → nhãn CL mạng.",

    # 10 - CL mạng
    "MỌI vấn đề về mạng DI ĐỘNG TRONG NƯỚC: sóng yếu, mất sóng, không gọi được, "
    "không nhắn tin được, data 3G/4G/5G kém, phủ sóng khu vực địa lý. "
    "Phân biệt: vấn đề dịch vụ CỐ ĐỊNH (internet, MyTV) → nhãn CL dịch vụ.",

    # 11 - Cước
    "Khách hàng phản ánh SỐ TIỀN cước: bị trừ không rõ nguyên nhân, cước sai, tính nhầm. "
    "Phản ánh đã thanh toán nhưng thuê bao vẫn bị khóa. "
    "Phân biệt: nếu thuê bao bị khóa do nợ cước và KH muốn mở lại → nhãn Khôi phục.",

    # 12 - Hỗ trợ KT
    "Hướng dẫn SỬ DỤNG dịch vụ, cấu hình thiết bị, đổi mật khẩu wifi/dịch vụ. "
    "Hỗ trợ kỹ thuật HĐDT, Econtract, SmartCA, chữ ký số. "
    "Dịch vụ VẪN HOẠT ĐỘNG, khách hàng cần hướng dẫn thao tác. "
    "Phân biệt: nếu dịch vụ MẤT HOÀN TOÀN, thiết bị hỏng → nhãn Báo hỏng.",

    # 13 - Báo hỏng
    "Dịch vụ MẤT HOÀN TOÀN hoặc thiết bị hư hỏng: modem không lên đèn, đứt cáp, mất kết nối. "
    "Báo hỏng dịch vụ BRCĐ hoặc MyTV, sự cố ngoại vi, đề nghị kỹ thuật đến kiểm tra. "
    "Phân biệt: nếu dịch vụ vẫn có nhưng chất lượng kém → nhãn CL dịch vụ.",
]

NUM_LABELS = len(TOPICS)
TOPIC_TO_IDX = {t: i for i, t in enumerate(TOPICS)}
IDX_TO_TOPIC = {i: t for i, t in enumerate(TOPICS)}
IDX_TO_SHORT = {i: t for i, t in enumerate(TOPIC_SHORT_NAMES)}


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
@dataclass
class ModelConfig:
    """Configuration for PhoBERT model"""

    # Encoder - PhoBERT-base-v2 for Vietnamese dialogue classification
    # Use with --customer_only for best coverage (customer messages are short)
    encoder_name: str = "models/phobert-base-v2/snapshots/e2375d266bdf39c6e8e9a87af16a5da3190b0cc8"
    max_length: int = 256
    hidden_size: int = 768

    # Classifier head
    classifier_dropout: float = 0.2
    hidden_dim: int = 512
    use_label_aware: bool = False  # True = Label-Aware Head (cosine similarity), False = Linear head


@dataclass
class TrainingConfig:
    """Configuration for training"""

    # Data split
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # Training params
    batch_size: int = 4  # Small batch for 200 samples
    num_epochs: int = 15
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 2  # Effective batch = 8

    # Early stopping
    min_delta: float = 0.001
    early_stopping_patience: int = 5

    # Loss weights
    focal_loss_weight: float = 0.8
    contrastive_loss_weight: float = 0.2

    # Focal Loss params
    focal_gamma_pos: float = 1.0
    focal_gamma_neg: float = 4.0
    focal_clip: float = 0.05

    # Contrastive Loss params
    contrastive_temperature: float = 0.07

    # Seeds for reproducibility
    seed: int = 42

    # Device
    device: str = "cuda"


@dataclass
class InferenceConfig:
    """Configuration for inference"""

    # Default threshold for label prediction
    default_threshold: float = 0.5

    # Per-label thresholds (optimized during training)
    use_optimized_thresholds: bool = True

    # Batch size for inference
    batch_size: int = 16


# =============================================================================
# DEFAULT CONFIGURATIONS
# =============================================================================
MODEL_CONFIG = ModelConfig()
TRAINING_CONFIG = TrainingConfig()
INFERENCE_CONFIG = InferenceConfig()


# =============================================================================
# SPEAKER TOKENS
# =============================================================================
SPEAKER_TOKENS = {
    "Khách_hàng": "[KH]",
    "Bot": "[BOT]",
    "Tư_vấn_viên": "[TVV]",
}

# Noise words to filter (Vietnamese filler words)
NOISE_WORDS = [
    "dạ", "vâng", "ạ", "à", "ừ", "uhm", "ok", "okay", "vậy", "thôi",
    "nha", "nhé", "nhá", "hen", "ha", "hả", "hở", "ơi", "ới", "này",
    "kia", "đó", "đây", "thế", "sao", "gì", "chi", "nào", "được", "rồi",
]


# =============================================================================
# ENVIRONMENT VARIABLES
# =============================================================================
def load_env():
    """Load environment variables from .env file"""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()


# Load environment variables on import
load_env()
