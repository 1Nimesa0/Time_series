"""
Xuất dữ liệu GTZAN sang định dạng .pt cho framework CoTMix (AdaTime).

CoTMix yêu cầu 4 file cho mỗi cặp miền (source/target):
    train_0.pt, test_0.pt  -> Clean (Source)
    train_1.pt, test_1.pt  -> Noisy  (Target)

Mỗi file là dict:
    {"samples": Tensor [N, 1, 128, 1292], "labels": Tensor [N]}

Định dạng 2D khớp ResNet18/CRNN baseline và CoTMix backbone 2D.

Cách chạy:
    python export_cotmix_gtzan.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from module1_preprocessing.config import (
    FEATURES_CLEAN_DIR,
    FEATURES_NOISY_DIR,
    FEATURES_NPY_DIR,
)
from module2_dataset.dataset import normalize_spectrogram

PROJECT_ROOT = Path(__file__).resolve().parent
COTMIX_DATA_DIR = PROJECT_ROOT / "CoTMix" / "data" / "GTZAN"
SPLIT_MANIFEST = FEATURES_NPY_DIR / "split_manifest.json"


def load_split_manifest() -> dict:
    """Đọc file phân chia từ Module 2."""
    if not SPLIT_MANIFEST.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {SPLIT_MANIFEST}. Hãy chạy Module 2 trước."
        )
    with SPLIT_MANIFEST.open(encoding="utf-8") as file:
        return json.load(file)


def load_samples_from_split(
    split_items: list[dict],
    domain: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Nạp danh sách mẫu từ split_manifest.

    domain: 'clean' hoặc 'noisy'
    Trả về samples [N, 1, 128, 1292] và labels [N].
    """
    root = FEATURES_CLEAN_DIR if domain == "clean" else FEATURES_NOISY_DIR

    sample_list: list[np.ndarray] = []
    label_list: list[int] = []

    for item in split_items:
        npy_path = root / item["path"]
        if not npy_path.exists():
            raise FileNotFoundError(f"Thiếu file: {npy_path}")

        feature = np.load(npy_path).astype(np.float32)
        feature = normalize_spectrogram(feature)
        # [F, T] -> [1, F, T]
        feature = feature[np.newaxis, ...]
        sample_list.append(feature)
        label_list.append(int(item["label"]))

    samples = torch.from_numpy(np.stack(sample_list, axis=0))
    labels = torch.tensor(label_list, dtype=torch.long)
    return samples, labels


def save_domain_pack(
    split_name: str,
    domain_id: str,
    domain: str,
    manifest: dict,
) -> Path:
    """Lưu train_{id}.pt và test_{id}.pt cho một miền."""
    COTMIX_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if split_name not in ("train", "test"):
        raise ValueError("split_name phải là 'train' hoặc 'test'")

    samples, labels = load_samples_from_split(manifest[split_name], domain)
    output_path = COTMIX_DATA_DIR / f"{split_name}_{domain_id}.pt"
    torch.save({"samples": samples, "labels": labels}, output_path)
    return output_path


def export_all() -> None:
    """Xuất đủ 4 file .pt cho CoTMix."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    manifest = load_split_manifest()

    print("=" * 60)
    print("XUẤT DỮ LIỆU GTZAN CHO CoTMix (2D)")
    print("=" * 60)

    files = [
        save_domain_pack("train", "0", "clean", manifest),
        save_domain_pack("test", "0", "clean", manifest),
        save_domain_pack("train", "1", "noisy", manifest),
        save_domain_pack("test", "1", "noisy", manifest),
    ]

    for path in files:
        data = torch.load(path, weights_only=False)
        shape = tuple(data["samples"].shape)
        print(f"  {path.name}: samples {shape}, labels {tuple(data['labels'].shape)}")

    print(f"\nHoàn tất. Thư mục đích: {COTMIX_DATA_DIR}")
    print("\nHuấn luyện CoTMix 2D (từ thư mục gốc dự án):")
    print("  python train_cotmix_gtzan.py --device cuda:0")


if __name__ == "__main__":
    export_all()
