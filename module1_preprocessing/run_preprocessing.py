"""
Module 1 - Script chính chạy toàn bộ pipeline tiền xử lý.

Cách cài đặt (chạy một lần):
    pip install -r requirements.txt

Cách chạy từ thư mục gốc dự án (D:\\Time Series):
    python -m module1_preprocessing.run_preprocessing

Hoặc:
    python module1_preprocessing/run_preprocessing.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tqdm import tqdm

# Windows console (cp1252/cp1258) có thể không in được tiếng Việt
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Đảm bảo import được khi chạy trực tiếp file .py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from module1_preprocessing.config import (  # noqa: E402
    FEATURES_CLEAN_DIR,
    FEATURES_NPY_DIR,
    FEATURES_NOISY_DIR,
    FMAX,
    GENRES_NOISY_DIR,
    GENRES_ORIGINAL_DIR,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    RANDOM_SEED,
    SAMPLE_RATE,
    TARGET_DURATION_SEC,
    TARGET_NUM_SAMPLES,
    TARGET_SNR_DB,
)
from module1_preprocessing.preprocessing import (  # noqa: E402
    build_output_paths,
    create_rng_for_file,
    extract_log_mel_spectrogram,
    fix_audio_length,
    iter_music_files,
    load_audio,
    load_noise_pool,
    mix_audio_at_snr,
    save_feature_npy,
    save_wav,
    setup_output_directories,
)


def save_processing_metadata() -> None:
    """Lưu file metadata mô tả cấu hình xử lý (hữu ích cho báo cáo)."""
    metadata = {
        "source_domain": str(GENRES_ORIGINAL_DIR),
        "target_domain_audio": str(GENRES_NOISY_DIR),
        "features_clean": str(FEATURES_CLEAN_DIR),
        "features_noisy": str(FEATURES_NOISY_DIR),
        "sample_rate": SAMPLE_RATE,
        "target_duration_sec": TARGET_DURATION_SEC,
        "target_num_samples": TARGET_NUM_SAMPLES,
        "target_snr_db": TARGET_SNR_DB,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "fmax": FMAX,
        "random_seed": RANDOM_SEED,
    }
    metadata_path = FEATURES_NPY_DIR / "processing_config.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def run_pipeline() -> None:
    """
    Chạy pipeline đầy đủ cho toàn bộ GTZAN:
        đọc -> chuẩn hóa độ dài -> trộn nhiễu -> trích xuất -> lưu file.
    """
    print("=" * 70)
    print("MODULE 1: DATA PIPELINE & PREPROCESSING")
    print("=" * 70)

    # Bước 0: Tạo thư mục đầu ra
    setup_output_directories()
    save_processing_metadata()

    # Bước 1: Thu thập danh sách file
    music_files = list(iter_music_files())
    noise_files = load_noise_pool()

    print(f"\n[Số file nhạc gốc]     : {len(music_files)}")
    print(f"[Số file nhiễu]        : {len(noise_files)}")
    print(f"[SNR mục tiêu]         : {TARGET_SNR_DB} dB")
    print(f"[Độ dài chuẩn]         : {TARGET_DURATION_SEC}s ({TARGET_NUM_SAMPLES} mẫu)")
    print(f"[Log-Mel shape dự kiến]: ({N_MELS}, time_frames)\n")

    skipped_files: list[dict[str, str]] = []
    processed_count = 0

    # Bước 2: Duyệt từng file nhạc với thanh tiến trình
    for music_path in tqdm(
        music_files,
        desc="Xử lý GTZAN",
        unit="file",
        ncols=100,
    ):
        # --- 2.1 Đọc và chuẩn hóa âm thanh sạch (Source Domain) ---
        clean_audio = load_audio(music_path, sample_rate=SAMPLE_RATE)
        if clean_audio is None:
            skip_reason = "Không đọc được file WAV (header không hợp lệ hoặc file hỏng)"
            skipped_files.append({
                "file": str(music_path.relative_to(GENRES_ORIGINAL_DIR)),
                "reason": skip_reason,
            })
            tqdm.write(f"[BỎ QUA] {music_path.name}: {skip_reason}")
            continue

        clean_audio = fix_audio_length(clean_audio, target_num_samples=TARGET_NUM_SAMPLES)

        # --- 2.2 Chọn ngẫu nhiên một file nhiễu (có seed theo tên file) ---
        file_rng = create_rng_for_file(music_path.stem)
        chosen_noise_path = file_rng.choice(noise_files)
        noise_audio = load_audio(chosen_noise_path, sample_rate=SAMPLE_RATE)
        if noise_audio is None:
            skip_reason = f"Không đọc được file nhiễu: {chosen_noise_path.name}"
            skipped_files.append({
                "file": str(music_path.relative_to(GENRES_ORIGINAL_DIR)),
                "reason": skip_reason,
            })
            tqdm.write(f"[BỎ QUA] {music_path.name}: {skip_reason}")
            continue

        # --- 2.3 Trộn nhiễu theo SNR cố định (Target Domain) ---
        noisy_audio = mix_audio_at_snr(
            clean_audio=clean_audio,
            noise_audio=noise_audio,
            snr_db=TARGET_SNR_DB,
            rng=file_rng,
        )

        # --- 2.4 Trích xuất Log-Mel Spectrogram cho cả hai miền ---
        clean_feature = extract_log_mel_spectrogram(clean_audio, sample_rate=SAMPLE_RATE)
        noisy_feature = extract_log_mel_spectrogram(noisy_audio, sample_rate=SAMPLE_RATE)

        # --- 2.5 Xây dựng đường dẫn lưu giữ cấu trúc thể loại ---
        _, noisy_wav_path, _ = build_output_paths(
            source_wav_path=music_path,
            source_root=GENRES_ORIGINAL_DIR,
            audio_output_root=GENRES_NOISY_DIR,
            feature_output_root=FEATURES_NOISY_DIR,
        )
        _, _, clean_feature_path = build_output_paths(
            source_wav_path=music_path,
            source_root=GENRES_ORIGINAL_DIR,
            audio_output_root=GENRES_NOISY_DIR,
            feature_output_root=FEATURES_CLEAN_DIR,
        )
        _, _, noisy_feature_path = build_output_paths(
            source_wav_path=music_path,
            source_root=GENRES_ORIGINAL_DIR,
            audio_output_root=GENRES_NOISY_DIR,
            feature_output_root=FEATURES_NOISY_DIR,
        )

        # --- 2.6 Lưu kết quả ---
        save_wav(noisy_wav_path, noisy_audio, sample_rate=SAMPLE_RATE)
        save_feature_npy(clean_feature_path, clean_feature)
        save_feature_npy(noisy_feature_path, noisy_feature)
        processed_count += 1

    skipped_manifest = FEATURES_NPY_DIR / "skipped_files.json"
    with skipped_manifest.open("w", encoding="utf-8") as manifest_file:
        json.dump(skipped_files, manifest_file, indent=2, ensure_ascii=False)

    print("\nHoàn tất Module 1!")
    print(f"  - Đã xử lý thành công: {processed_count}/{len(music_files)} file")
    if skipped_files:
        print(f"  - Đã bỏ qua          : {len(skipped_files)} file (xem skipped_files.json)")
    print(f"  - Âm thanh có nhiễu : {GENRES_NOISY_DIR}")
    print(f"  - Đặc trưng sạch    : {FEATURES_CLEAN_DIR}")
    print(f"  - Đặc trưng có nhiễu: {FEATURES_NOISY_DIR}")
    print(f"  - Metadata          : {FEATURES_NPY_DIR / 'processing_config.json'}")


if __name__ == "__main__":
    run_pipeline()
