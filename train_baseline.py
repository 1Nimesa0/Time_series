"""
Module 3 - Huấn luyện Baseline ResNet18 cho phân loại thể loại nhạc GTZAN.

Mô hình học trên Source Domain (ảnh phổ clean) và được đánh giá cross-domain
ở Module 4 (test_clean vs test_noisy).

Cách chạy từ thư mục gốc dự án (D:\\Time Series):
    python train_baseline.py
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from module1_preprocessing.config import RANDOM_SEED
from module2_dataset.dataset import build_dataloaders

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Siêu tham số huấn luyện
# ---------------------------------------------------------------------------
NUM_CLASSES = 10
NUM_EPOCHS = 25
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

# ReduceLROnPlateau: giảm LR khi val_loss không cải thiện
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_baseline_resnet18.pth"


@dataclass
class EpochMetrics:
    """Lưu các chỉ số sau mỗi epoch."""

    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


def get_device() -> torch.device:
    """
    Tự động chọn thiết bị tính toán.

    Ưu tiên GPU (CUDA) nếu khả dụng, ngược lại dùng CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Thiết bị] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[Thiết bị] CPU (không phát hiện CUDA)")
    return device


def build_resnet18_baseline(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """
    Xây dựng ResNet18 tùy chỉnh cho ảnh phổ 1 kênh và 10 lớp GTZAN.

    Hai thay đổi quan trọng so với ResNet18 ImageNet gốc:

    1) conv1 (lớp Convolution đầu tiên):
       - Gốc: Conv2d(3, 64, ...) nhận ảnh RGB 3 kênh.
       - Sửa: Conv2d(1, 64, ...) nhận spectrogram 1 kênh [1, H, W].
       - Transfer learning: lấy TRUNG BÌNH trọng số 3 kênh RGB pretrained
         để khởi tạo 1 kênh đầu vào, giữ lại kiến thức bộ lọc cạnh/texture.

         Công thức: W_new[1, :, :, :] = mean(W_old[3, :, :, :], dim=0)

    2) fc (lớp Fully Connected cuối):
       - Gốc: Linear(512, 1000) cho 1000 lớp ImageNet.
       - Sửa: Linear(512, 10) cho 10 thể loại nhạc GTZAN.

    ResNet18 đã có sẵn nn.AdaptiveAvgPool2d((1, 1)) trước fc, nên có thể
    xử lý spectrogram có chiều rộng thời gian bất kỳ (ví dụ W=1292)
    mà không cần thay đổi kiến trúc pooling.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    # --- Sửa conv1: 3 kênh RGB -> 1 kênh Grayscale/Spectrogram ---
    old_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv1.out_channels,
        kernel_size=old_conv1.kernel_size,
        stride=old_conv1.stride,
        padding=old_conv1.padding,
        bias=False,
    )

    if pretrained:
        # Gộp trọng số 3 kênh pretrained thành 1 kênh (giữ kiến thức transfer)
        with torch.no_grad():
            model.conv1.weight.copy_(
                old_conv1.weight.mean(dim=1, keepdim=True)
            )

    # --- Sửa fc: 1000 lớp ImageNet -> 10 lớp GTZAN ---
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """
    Một epoch huấn luyện trên train_loader (Source Domain - clean).

    Trả về:
        average_loss, accuracy
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
  Đánh giá mô hình trên val_loader (không cập nhật trọng số).

    model.eval() tắt Dropout/BatchNorm training mode.
    torch.no_grad() tiết kiệm bộ nhớ vì không lưu gradient.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def save_checkpoint(
    model: nn.Module,
    epoch: int,
    metrics: EpochMetrics,
    path: Path = CHECKPOINT_PATH,
) -> None:
    """Lưu trọng số mô hình tốt nhất kèm metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_loss": metrics.val_loss,
            "val_accuracy": metrics.val_accuracy,
            "train_loss": metrics.train_loss,
            "train_accuracy": metrics.train_accuracy,
            "num_classes": NUM_CLASSES,
            "architecture": "resnet18",
        },
        path,
    )


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định seed để tái lập kết quả huấn luyện."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_baseline(
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> None:
    """Hàm chính: huấn luyện ResNet18 baseline và lưu checkpoint tốt nhất."""
    print("=" * 70)
    print("MODULE 3: HUẤN LUYỆN BASELINE ResNet18")
    print("=" * 70)

    set_seed()
    device = get_device()

    # Import DataLoader từ Module 2
    bundle = build_dataloaders()
    train_loader = bundle.train_loader
    val_loader = bundle.val_loader

    print(f"\n[Số batch train/epoch]: {len(train_loader)}")
    print(f"[Số batch val/epoch]  : {len(val_loader)}")
    print(f"[Số epoch]              : {num_epochs}")
    print(f"[Learning rate]         : {learning_rate}")

    model = build_resnet18_baseline(num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)

    # CrossEntropyLoss: hàm mất mát chuẩn cho phân loại đa lớp
    criterion = nn.CrossEntropyLoss()

    # AdamW: Adam + weight decay tách riêng (ổn định hơn cho fine-tuning)
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    # Giảm LR khi val_loss không giảm sau `patience` epoch
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
    )

    best_val_accuracy = 0.0
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        metrics = EpochMetrics(
            train_loss=train_loss,
            train_accuracy=train_acc,
            val_loss=val_loss,
            val_accuracy=val_acc,
        )

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch [{epoch:02d}/{num_epochs}] "
            f"| Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}% "
            f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}% "
            f"| Time: {epoch_time:.1f}s"
        )

        # Lưu checkpoint khi Val Accuracy tốt hơn mọi epoch trước
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_val_loss = val_loss
            save_checkpoint(model, epoch, metrics)
            print(
                f"  -> Lưu checkpoint mới: {CHECKPOINT_PATH.name} "
                f"(Val Acc = {val_acc * 100:.2f}%)"
            )

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("HOÀN TẤT HUẤN LUYỆN")
    print("=" * 70)
    print(f"Thời gian tổng       : {total_time / 60:.1f} phút")
    print(f"Val Accuracy tốt nhất: {best_val_accuracy * 100:.2f}%")
    print(f"Val Loss tốt nhất    : {best_val_loss:.4f}")
    print(f"Checkpoint           : {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train_baseline()
