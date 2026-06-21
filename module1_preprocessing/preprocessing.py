"""
Module 1 - Các hàm tiền xử lý âm thanh và trích xuất đặc trưng.

Luồng xử lý chính:
    1. Đọc file .wav gốc từ GTZAN
    2. Chuẩn hóa độ dài về 30 giây (cắt hoặc pad)
    3. Trộn nhiễu môi trường theo SNR cố định
    4. Biến đổi Log-Mel Spectrogram và lưu file .npy
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import soundfile as sf

from module1_preprocessing.config import (
    AUDIO_EXTENSIONS,
    ENVIRONMENTAL_NOISES_DIR,
    FMAX,
    GENRES_ORIGINAL_DIR,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    RANDOM_SEED,
    SAMPLE_RATE,
    TARGET_NUM_SAMPLES,
    TARGET_SNR_DB,
)


def is_valid_wav_header(file_path: Path) -> bool:
    """
    Kiểm tra nhanh header WAV chuẩn (RIFF....WAVE).

    File GTZAN bị lỗi (ví dụ jazz.00054.wav) thường không có header RIFF
  dù vẫn mang phần mở rộng .wav.
    """
    try:
        with file_path.open("rb") as wav_file:
            header = wav_file.read(12)
    except OSError:
        return False

    if len(header) < 12:
        return False

    return header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def setup_output_directories() -> None:
    """
    Tạo các thư mục đầu ra nếu chưa tồn tại.

    Cấu trúc sau khi chạy:
        data/
        ├── genres_original/      (có sẵn)
        ├── environmental_noises/ (có sẵn)
        ├── genres_noisy/         (file .wav đã trộn nhiễu)
        └── features_npy/
            ├── clean/            (spectrogram từ âm thanh sạch)
            └── noisy/            (spectrogram từ âm thanh có nhiễu)
    """
    from module1_preprocessing.config import (
        FEATURES_CLEAN_DIR,
        FEATURES_NOISY_DIR,
        GENRES_NOISY_DIR,
    )

    for directory in (
        GENRES_NOISY_DIR,
        FEATURES_CLEAN_DIR,
        FEATURES_NOISY_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def collect_wav_files(root_dir: Path) -> list[Path]:
    """Thu thập tất cả file .wav trong thư mục (đệ quy)."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {root_dir}")

    files = sorted(
        path
        for path in root_dir.rglob("*")
        if path.is_file() and path.suffix in AUDIO_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"Không có file .wav nào trong: {root_dir}")
    return files


def load_audio(
    file_path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray | None:
    """
    Đọc file âm thanh và resample về sample_rate mong muốn.

    librosa.load() trả về:
        y: mảng 1D amplitude (mono)
        sr: tần số lấy mẫu thực tế (sau resample = sample_rate)

    Trả về None nếu file hỏng hoặc không đọc được (GTZAN có file lỗi nổi tiếng).
    """
    if not is_valid_wav_header(file_path):
        return None

    try:
        audio, _ = librosa.load(file_path, sr=sample_rate, mono=True)
        return audio.astype(np.float32)
    except Exception:
        return None


def fix_audio_length(
    audio: np.ndarray,
    target_num_samples: int = TARGET_NUM_SAMPLES,
) -> np.ndarray:
    """
    Cắt hoặc pad tín hiệu về đúng số mẫu cố định.

    Toán học:
        - Nếu len(audio) > target: lấy target mẫu đầu tiên (cắt bỏ phần dư).
        - Nếu len(audio) < target: pad thêm số 0 ở cuối (zero-padding).
          Zero-padding không làm thay đổi năng lượng của phần tín hiệu thực,
          giúp mọi clip có cùng kích thước đầu vào cho CNN.
    """
    current_length = len(audio)

    if current_length > target_num_samples:
        return audio[:target_num_samples]

    if current_length < target_num_samples:
        padding = target_num_samples - current_length
        return np.pad(audio, (0, padding), mode="constant", constant_values=0.0)

    return audio


def prepare_noise_segment(
    noise: np.ndarray,
    target_length: int,
    rng: random.Random,
) -> np.ndarray:
    """
    Điều chỉnh đoạn nhiễu có cùng độ dài với tín hiệu nhạc.

    Chiến lược:
        - Nhiễu dài hơn nhạc  -> cắt ngẫu nhiên một cửa sổ liên tiếp.
        - Nhiễu ngắn hơn nhạc  -> lặp (tile) nhiễu rồi cắt đúng target_length.
    """
    if len(noise) == 0:
        raise ValueError("File nhiễu rỗng, không thể trộn.")

    if len(noise) >= target_length:
        start = rng.randint(0, len(noise) - target_length)
        return noise[start : start + target_length]

    repeats = int(np.ceil(target_length / len(noise)))
    tiled = np.tile(noise, repeats)
    return tiled[:target_length]


def compute_signal_power(signal: np.ndarray) -> float:
    """
    Tính công suất trung bình của tín hiệu.

    Công thức: P = (1/N) * sum(x[n]^2)

    Đây là năng lượng trung bình trên mỗi mẫu, dùng để tính SNR.
    """
    return float(np.mean(signal ** 2))


def mix_audio_at_snr(
    clean_audio: np.ndarray,
    noise_audio: np.ndarray,
    snr_db: float = TARGET_SNR_DB,
    rng: random.Random | None = None,
) -> np.ndarray:
    """
    Trộn tín hiệu sạch với nhiễu theo SNR mục tiêu (dB).

    Định nghĩa SNR (Signal-to-Noise Ratio):
        SNR_dB = 10 * log10(P_signal / P_noise)

    Suy ra công suất nhiễu mục tiêu:
        P_noise_target = P_signal / 10^(SNR_dB / 10)

    Hệ số scale cho nhiễu:
        alpha = sqrt(P_noise_target / P_noise_raw)

    Tín hiệu hỗn hợp:
        y_noisy = y_clean + alpha * noise_segment
    """
    if rng is None:
        rng = random.Random(RANDOM_SEED)

    noise_segment = prepare_noise_segment(
        noise=noise_audio,
        target_length=len(clean_audio),
        rng=rng,
    )

    signal_power = compute_signal_power(clean_audio)
    noise_power = compute_signal_power(noise_segment)

    # Tránh chia cho 0 khi file nhiễu gần như im lặng
    if noise_power < 1e-12:
        return clean_audio.copy()

    # P_noise_target = P_signal / 10^(SNR/10)
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale_factor = np.sqrt(target_noise_power / noise_power)
    noisy_audio = clean_audio + scale_factor * noise_segment

    # Chuẩn hóa nhẹ nếu vượt biên [-1, 1] để tránh clipping khi lưu .wav
    peak = np.max(np.abs(noisy_audio))
    if peak > 1.0:
        noisy_audio = noisy_audio / peak

    return noisy_audio.astype(np.float32)


def extract_log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    fmax: float = FMAX,
) -> np.ndarray:
    """
    Biến đổi tín hiệu 1D thành Log-Mel Spectrogram 2D.

    Các bước toán học (librosa):

    1) STFT (Short-Time Fourier Transform):
       Phân tích tín hiệu theo từng khung thời gian ngắn, tạo phổ tần số phức.

    2) Mel Spectrogram:
       Gộp các bin tần số FFT vào N_MELS băng Mel.
       Thang Mel mô phỏng cách tai người cảm nhận cao độ (pitch):
       ΔMel ∝ Δlog(f)  -> tần số thấp có độ phân giải cao hơn.

    3) Log scale (power_to_db):
       Mel_power_dB = 10 * log10(mel_power / ref)
       Biến đổi log giúp nén dải động và ổn định giá trị đầu vào cho CNN.

    Kích thước đầu ra: (n_mels, time_frames)
    """
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
        power=2.0,  # Sử dụng công suất (bình phương biên độ)
    )

    log_mel = librosa.power_to_db(mel_power, ref=np.max)
    return log_mel.astype(np.float32)


def save_wav(file_path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Lưu mảng amplitude ra file .wav."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(file_path, audio, sample_rate)


def save_feature_npy(file_path: Path, feature: np.ndarray) -> None:
    """Lưu mảng Log-Mel Spectrogram ra file .npy."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(file_path, feature)


def build_output_paths(
    source_wav_path: Path,
    source_root: Path,
    audio_output_root: Path,
    feature_output_root: Path,
) -> tuple[Path, Path, Path]:
    """
    Xây dựng đường dẫn đầu ra giữ nguyên cấu trúc thể loại của GTZAN.

    Ví dụ:
        genres_original/blues/blues.00000.wav
        -> genres_noisy/blues/blues.00000.wav
        -> features_npy/clean/blues/blues.00000.npy
    """
    relative_path = source_wav_path.relative_to(source_root)
    noisy_wav_path = audio_output_root / relative_path
    feature_path = feature_output_root / relative_path.with_suffix(".npy")
    return relative_path, noisy_wav_path, feature_path


def create_rng_for_file(file_stem: str, base_seed: int = RANDOM_SEED) -> random.Random:
    """
    Tạo bộ sinh số ngẫu nhiên riêng cho từng file nhạc.

    Cùng một file nhạc sẽ luôn ghép với cùng một file nhiễu (nếu chạy lại),
    giúp thí nghiệm có thể tái lập (reproducible).
    """
    # Dùng MD5 thay vì hash() để kết quả không đổi giữa các phiên Python
    digest = hashlib.md5(file_stem.encode("utf-8")).hexdigest()
    file_seed = base_seed + (int(digest, 16) % 10_000_000)
    return random.Random(file_seed)


def iter_music_files() -> Iterable[Path]:
    """Duyệt tất cả file nhạc GTZAN trong genres_original."""
    return collect_wav_files(GENRES_ORIGINAL_DIR)


def load_noise_pool() -> list[Path]:
    """Nạp danh sách file nhiễu từ environmental_noises."""
    return collect_wav_files(ENVIRONMENTAL_NOISES_DIR)
