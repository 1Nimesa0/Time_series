"""
Cấu hình đường dẫn và siêu tham số cho Module 1.

Tất cả đường dẫn được xây dựng từ DATA_ROOT để dễ thay đổi khi chuyển máy.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Đường dẫn gốc dữ liệu
# ---------------------------------------------------------------------------
DATA_ROOT = Path(r"D:\Time Series\data")

# Thư mục đầu vào (đã có sẵn trên máy)
GENRES_ORIGINAL_DIR = DATA_ROOT / "genres_original"
ENVIRONMENTAL_NOISES_DIR = DATA_ROOT / "environmental_noises"

# Thư mục đầu ra (script sẽ tự tạo nếu chưa tồn tại)
GENRES_NOISY_DIR = DATA_ROOT / "genres_noisy"
FEATURES_NPY_DIR = DATA_ROOT / "features_npy"
FEATURES_CLEAN_DIR = FEATURES_NPY_DIR / "clean"
FEATURES_NOISY_DIR = FEATURES_NPY_DIR / "noisy"

# ---------------------------------------------------------------------------
# Tham số xử lý tín hiệu âm thanh
# ---------------------------------------------------------------------------
SAMPLE_RATE = 22050          # Tần số lấy mẫu chuẩn của GTZAN (Hz)
TARGET_DURATION_SEC = 30.0   # Độ dài cố định mỗi clip (giây)
TARGET_SNR_DB = 10.0         # Tỷ lệ Signal-to-Noise Ratio khi trộn nhiễu (dB)

# Số mẫu cố định = SAMPLE_RATE * TARGET_DURATION_SEC = 661_500 mẫu
TARGET_NUM_SAMPLES = int(SAMPLE_RATE * TARGET_DURATION_SEC)

# ---------------------------------------------------------------------------
# Tham số trích xuất Log-Mel Spectrogram (librosa)
# ---------------------------------------------------------------------------
N_MELS = 128       # Số băng tần Mel (trục tần số của ảnh 2D)
N_FFT = 2048       # Kích thước cửa sổ FFT
HOP_LENGTH = 512   # Bước nhảy giữa các khung thời gian
FMAX = 8000        # Tần số Mel tối đa (Hz), phù hợp nhạc GTZAN

# ---------------------------------------------------------------------------
# Khác
# ---------------------------------------------------------------------------
RANDOM_SEED = 42   # Hạt giống ngẫu nhiên để chọn file nhiễu có thể tái lập
AUDIO_EXTENSIONS = {".wav", ".WAV"}
