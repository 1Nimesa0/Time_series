"""
Module 2 - PyTorch Dataset & DataLoader.

Chức năng chính:
    1. Phân chia stratified Train / Val / Test (80% / 10% / 10%)
    2. Custom Dataset đọc file .npy (clean hoặc noisy)
    3. Khởi tạo các DataLoader phục vụ huấn luyện và đánh giá cross-domain

Cách chạy sanity check:
    python -m module2_dataset.dataset
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from module1_preprocessing.config import (
    FEATURES_CLEAN_DIR,
    FEATURES_NOISY_DIR,
    FEATURES_NPY_DIR,
    RANDOM_SEED,
)

# ---------------------------------------------------------------------------
# Siêu tham số DataLoader
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 0          # Windows: nên để 0 để tránh lỗi multiprocessing
PIN_MEMORY = True        # Tăng tốc copy lên GPU nếu có CUDA

# Tỷ lệ phân chia: 80% train, 10% val, 10% test
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

DomainFlag = Literal["clean", "noisy"]


@dataclass
class SplitIndices:
    """Lưu chỉ số (index) của từng tập sau khi phân chia."""

    train: list[int]
    val: list[int]
    test: list[int]


@dataclass
class DatasetBundle:
    """Gói dữ liệu gồm danh sách đường dẫn, nhãn và các DataLoader."""

    file_paths: list[Path]
    labels: list[int]
    genre_to_idx: dict[str, int]
    idx_to_genre: dict[int, str]
    splits: SplitIndices
    train_loader: DataLoader
    val_loader: DataLoader
    test_clean_loader: DataLoader
    test_noisy_loader: DataLoader


def get_genre_label_maps(features_root: Path = FEATURES_CLEAN_DIR) -> tuple[dict[str, int], dict[int, str]]:
    """
    Tạo ánh xạ tên thể loại <-> chỉ số lớp (0..9).

    Sắp xếp theo alphabet để thứ tự nhãn cố định giữa các lần chạy.
    """
    genre_names = sorted(
        folder.name
        for folder in features_root.iterdir()
        if folder.is_dir()
    )
    genre_to_idx = {name: idx for idx, name in enumerate(genre_names)}
    idx_to_genre = {idx: name for name, idx in genre_to_idx.items()}
    return genre_to_idx, idx_to_genre


def collect_feature_paths(
    features_root: Path = FEATURES_CLEAN_DIR,
    genre_to_idx: dict[str, int] | None = None,
) -> tuple[list[Path], list[int]]:
    """
    Thu thập toàn bộ file .npy từ thư mục clean và gán nhãn theo tên thư mục.

    Lưu ý: GTZAN gốc có 1000 file nhưng jazz.00054.wav bị hỏng nên Module 1
    chỉ tạo được 999 file .npy. Phân chia stratified dựa trên số mẫu thực tế.
    """
    if genre_to_idx is None:
        genre_to_idx, _ = get_genre_label_maps(features_root)

    file_paths: list[Path] = []
    labels: list[int] = []

    for genre_name, label_idx in sorted(genre_to_idx.items(), key=lambda item: item[1]):
        genre_dir = features_root / genre_name
        if not genre_dir.exists():
            continue

        for npy_path in sorted(genre_dir.glob("*.npy")):
            # Đảm bảo cặp clean/noisy tồn tại đồng bộ trước khi đưa vào tập
            relative_path = npy_path.relative_to(features_root)
            noisy_path = FEATURES_NOISY_DIR / relative_path
            if not noisy_path.exists():
                continue

            file_paths.append(npy_path)
            labels.append(label_idx)

    if not file_paths:
        raise FileNotFoundError(
            f"Không tìm thấy file .npy hợp lệ trong {features_root}. "
            "Hãy chạy Module 1 trước."
        )

    return file_paths, labels


def create_stratified_splits(
    labels: list[int],
    random_state: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> SplitIndices:
    """
    Phân chia stratified thành Train / Val / Test.

    Cơ chế:
        - Bước 1: Tách 80% Train, 20% còn lại (Val + Test)
        - Bước 2: Chia đôi phần 20% thành Val (10%) và Test (10%)

    Tham số stratify=labels đảm bảo mỗi thể loại chiếm cùng tỷ lệ trong
    cả 3 tập (ví dụ: jazz có 99 mẫu thì ~79 train, ~10 val, ~10 test).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Tổng tỷ lệ Train + Val + Test phải bằng 1.0")

    indices = np.arange(len(labels))

    # Bước 1: Train (80%) vs Temp (20% = Val + Test)
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        stratify=labels,
    )

    # Bước 2: Val (10%) vs Test (10%) từ temp
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_ratio / (val_ratio + test_ratio),  # = 0.5
        random_state=random_state,
        stratify=temp_labels,
    )

    return SplitIndices(
        train=train_idx.tolist(),
        val=val_idx.tolist(),
        test=test_idx.tolist(),
    )


def save_split_manifest(
    file_paths: list[Path],
    labels: list[int],
    splits: SplitIndices,
    idx_to_genre: dict[int, str],
    output_path: Path = FEATURES_NPY_DIR / "split_manifest.json",
) -> None:
    """Lưu thông tin phân chia ra JSON để tái lập thí nghiệm ở Module 3/4."""

    def _serialize(indices: list[int]) -> list[dict[str, str | int]]:
        return [
            {
                "path": str(file_paths[i].relative_to(FEATURES_CLEAN_DIR)),
                "label": labels[i],
                "genre": idx_to_genre[labels[i]],
            }
            for i in indices
        ]

    manifest = {
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "total_samples": len(file_paths),
        "train_count": len(splits.train),
        "val_count": len(splits.val),
        "test_count": len(splits.test),
        "train": _serialize(splits.train),
        "val": _serialize(splits.val),
        "test": _serialize(splits.test),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)


def normalize_spectrogram(feature: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa Log-Mel Spectrogram theo từng mẫu (per-sample).

    Công thức Min-Max về khoảng [0, 1]:
        x_norm = (x - min) / (max - min + eps)

    Giúp giá trị đầu vào ổn định cho CNN, đặc biệt khi dải động log-mel
    thay đổi giữa các bài hát.
    """
    feature_min = feature.min()
    feature_max = feature.max()
    return (feature - feature_min) / (feature_max - feature_min + 1e-8)


class MusicGenreDataset(Dataset):
    """
    Dataset tùy chỉnh đọc ảnh phổ Log-Mel từ file .npy.

    Tham số:
        file_paths: Danh sách đường dẫn file .npy (luôn trỏ tới thư mục clean)
        labels:     Nhãn số nguyên tương ứng (0..9)
        domain:     'clean' -> Source Domain, 'noisy' -> Target Domain
        normalize:  Có chuẩn hóa Min-Max per-sample hay không
    """

    def __init__(
        self,
        file_paths: list[Path],
        labels: list[int],
        domain: DomainFlag = "clean",
        normalize: bool = True,
    ) -> None:
        if len(file_paths) != len(labels):
            raise ValueError("file_paths và labels phải có cùng độ dài.")

        if domain not in ("clean", "noisy"):
            raise ValueError("domain phải là 'clean' hoặc 'noisy'.")

        self.file_paths = file_paths
        self.labels = labels
        self.domain = domain
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.file_paths)

    def _resolve_feature_path(self, clean_path: Path) -> Path:
        """Ánh xạ đường dẫn clean sang noisy (nếu cần) dựa trên relative path."""
        if self.domain == "clean":
            return clean_path

        relative_path = clean_path.relative_to(FEATURES_CLEAN_DIR)
        return FEATURES_NOISY_DIR / relative_path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean_path = self.file_paths[index]
        feature_path = self._resolve_feature_path(clean_path)

        # Đọc mảng 2D: shape (n_mels, time_frames) = (128, T)
        feature = np.load(feature_path).astype(np.float32)

        if self.normalize:
            feature = normalize_spectrogram(feature)

        # Thêm chiều kênh: (128, T) -> (1, 128, T) cho Conv2d
        tensor = torch.from_numpy(feature).unsqueeze(0)

        label = torch.tensor(self.labels[index], dtype=torch.long)
        return tensor, label


def _subset(items: list, indices: list[int]) -> list:
    """Lấy tập con theo danh sách chỉ số."""
    return [items[i] for i in indices]


def build_dataloaders(
    batch_size: int = BATCH_SIZE,
    random_state: int = RANDOM_SEED,
    num_workers: int = NUM_WORKERS,
    pin_memory: bool | None = None,
) -> DatasetBundle:
    """
    Xây dựng đầy đủ 4 DataLoader theo yêu cầu đồ án.

    DataLoader          | Miền dữ liệu | Tập        | shuffle
    --------------------|--------------|------------|--------
    train_loader        | clean        | train      | True
    val_loader          | clean        | val        | False
    test_clean_loader   | clean        | test       | False
    test_noisy_loader   | noisy        | test       | False
    """
    if pin_memory is None:
        pin_memory = PIN_MEMORY and torch.cuda.is_available()

    genre_to_idx, idx_to_genre = get_genre_label_maps()
    file_paths, labels = collect_feature_paths(genre_to_idx=genre_to_idx)
    splits = create_stratified_splits(labels, random_state=random_state)

    save_split_manifest(file_paths, labels, splits, idx_to_genre)

    train_paths = _subset(file_paths, splits.train)
    train_labels = _subset(labels, splits.train)
    val_paths = _subset(file_paths, splits.val)
    val_labels = _subset(labels, splits.val)
    test_paths = _subset(file_paths, splits.test)
    test_labels = _subset(labels, splits.test)

    train_dataset = MusicGenreDataset(train_paths, train_labels, domain="clean")
    val_dataset = MusicGenreDataset(val_paths, val_labels, domain="clean")
    test_clean_dataset = MusicGenreDataset(test_paths, test_labels, domain="clean")
    test_noisy_dataset = MusicGenreDataset(test_paths, test_labels, domain="noisy")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_clean_loader = DataLoader(
        test_clean_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_noisy_loader = DataLoader(
        test_noisy_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return DatasetBundle(
        file_paths=file_paths,
        labels=labels,
        genre_to_idx=genre_to_idx,
        idx_to_genre=idx_to_genre,
        splits=splits,
        train_loader=train_loader,
        val_loader=val_loader,
        test_clean_loader=test_clean_loader,
        test_noisy_loader=test_noisy_loader,
    )


def print_split_summary(bundle: DatasetBundle) -> None:
    """In thống kê phân chia để kiểm tra stratified balance."""
    print("=" * 70)
    print("MODULE 2: PHÂN CHIA DỮ LIỆU & DATALOADER")
    print("=" * 70)
    print(f"\nTổng số mẫu hợp lệ : {len(bundle.file_paths)}")
    print(f"Train / Val / Test : {len(bundle.splits.train)} / "
          f"{len(bundle.splits.val)} / {len(bundle.splits.test)}")
    print(f"Số lớp (thể loại)  : {len(bundle.genre_to_idx)}")
    print(f"Batch size         : {BATCH_SIZE}")
    print(f"Random seed        : {RANDOM_SEED}")

    for split_name, indices in [
        ("Train", bundle.splits.train),
        ("Val", bundle.splits.val),
        ("Test", bundle.splits.test),
    ]:
        counts: dict[str, int] = {g: 0 for g in bundle.genre_to_idx}
        for idx in indices:
            genre = bundle.idx_to_genre[bundle.labels[idx]]
            counts[genre] += 1
        print(f"\n[{split_name}] phân bố từng thể loại:")
        for genre in sorted(counts):
            print(f"  {genre:12s}: {counts[genre]}")


def run_sanity_check() -> None:
    """Kiểm tra nhanh shape tensor và nhãn từ train_loader."""
    bundle = build_dataloaders()
    print_split_summary(bundle)

    images, labels = next(iter(bundle.train_loader))
    print("\n--- SANITY CHECK: batch đầu tiên từ train_loader ---")
    print(f"Shape ảnh phổ (batch): {tuple(images.shape)}")
    print(f"  -> Giải thích: [batch_size, channels, n_mels, time_frames]")
    print(f"Shape nhãn (batch)   : {tuple(labels.shape)}")
    print(f"Giá trị nhãn mẫu     : {labels[:5].tolist()}")
    print(f"Dtype ảnh / nhãn     : {images.dtype} / {labels.dtype}")
    print(f"Khoảng giá trị ảnh   : min={images.min():.4f}, max={images.max():.4f}")

    # Kiểm tra cặp clean/noisy cùng index trong test
    clean_img, clean_lbl = next(iter(bundle.test_clean_loader))
    noisy_img, noisy_lbl = next(iter(bundle.test_noisy_loader))
    assert torch.equal(clean_lbl, noisy_lbl), "Nhãn test clean/noisy phải khớp nhau."
    print("\nSanity check PASSED.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_sanity_check()
