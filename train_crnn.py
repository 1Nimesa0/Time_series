"""
Module 3b - Huấn luyện CRNN (CNN + GRU) cho phân loại thể loại nhạc GTZAN.

CRNN khai thác CNN để trích xuất đặc trưng cục bộ theo thời gian,
sau đó dùng GRU hai chiều để mô hình hóa chuỗi thời gian dài (T=1292).

Cách chạy từ thư mục gốc dự án (D:\\Time Series):
    python train_crnn.py
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from module1_preprocessing.config import RANDOM_SEED
from module2_dataset.dataset import build_dataloaders
from train_baseline import evaluate, get_device, set_seed, train_one_epoch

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

SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5

# Siêu tham số CRNN
RNN_HIDDEN_SIZE = 128
RNN_NUM_LAYERS = 2

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "best_baseline_crnn.pth"


@dataclass
class EpochMetrics:
    """Lưu các chỉ số sau mỗi epoch."""

    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


class ConvBlock(nn.Module):
    """
    Một khối CNN: Conv2D -> BatchNorm -> ReLU -> MaxPool2d.

    pool_kernel / pool_stride được thiết kế để chủ yếu nén chiều tần số (F),
    giữ chiều thời gian (T) gần như nguyên vẹn cho phần RNN phía sau.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_kernel: tuple[int, int],
        pool_stride: tuple[int, int],
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MusicGenreCRNN(nn.Module):
    """
    CRNN phân loại Log-Mel Spectrogram [B, 1, 128, 1292].

    Luồng shape (với input tiêu chuẩn F=128, T=1292):

        [B, 1, 128, 1292]  đầu vào
            |
        CNN Block 1 (pool stride (2,2) trên cả F và T)
            -> [B, 32, 64, 646]
        CNN Block 2 (pool stride (2,1): giảm F, giữ T)
            -> [B, 64, 32, 645]
        CNN Block 3 (pool kernel (16,1): nén F xuống 2, giữ T)
            -> [B, 128, 2, 645]
            |
        permute + reshape (Bridge)
            -> [B, 645, 256]   (256 = 128 kênh x 2 bin tần số còn lại)
            |
        BiGRU (2 lớp, hidden=128, 2 chiều)
            -> [B, 645, 256]
            |
        AdaptiveAvgPool1d theo trục thời gian
            -> [B, 256]
            |
        Linear
            -> [B, 10]
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        rnn_hidden_size: int = RNN_HIDDEN_SIZE,
        rnn_num_layers: int = RNN_NUM_LAYERS,
    ) -> None:
        super().__init__()

        self.cnn = nn.Sequential(
            # Block 1: nén nhẹ cả F và T để giảm tải tính toán
            ConvBlock(
                in_channels=1,
                out_channels=32,
                pool_kernel=(2, 2),
                pool_stride=(2, 2),
            ),
            # Block 2: chỉ nén chiều tần số (stride T = 1)
            ConvBlock(
                in_channels=32,
                out_channels=64,
                pool_kernel=(2, 2),
                pool_stride=(2, 1),
            ),
            # Block 3: nén F từ 32 -> 2, giữ nguyên T
            ConvBlock(
                in_channels=64,
                out_channels=128,
                pool_kernel=(16, 1),
                pool_stride=(16, 1),
            ),
        )

        # Sau CNN: 128 kênh x 2 bin tần số = 256 feature mỗi bước thời gian
        self.cnn_freq_bins = 2
        self.cnn_out_channels = 128
        self.rnn_input_size = self.cnn_out_channels * self.cnn_freq_bins

        # GRU hai chiều: nhẹ hơn LSTM, phù hợp chuỗi dài
        self.gru = nn.GRU(
            input_size=self.rnn_input_size,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if rnn_num_layers > 1 else 0.0,
        )

        # Đầu ra GRU 2 chiều: hidden_size * 2
        self.rnn_output_size = rnn_hidden_size * 2

        # Gộp toàn bộ chuỗi thời gian thành một vector (thay vì chỉ lấy bước cuối)
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Linear(self.rnn_output_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T] = [B, 1, 128, 1292]
        cnn_out = self.cnn(x)
        # cnn_out: [B, 128, 2, T']  (T' ~ 645 sau các lớp pool)

        batch_size = cnn_out.size(0)
        time_steps = cnn_out.size(3)

        # Bridge: [B, C, F, T] -> [B, T, C*F] để GRU đọc theo thời gian
        # permute(0, 3, 1, 2): đưa T lên trước -> [B, T, C, F]
        sequence = cnn_out.permute(0, 3, 1, 2).contiguous()
        # reshape: gộp C và F thành vector đặc trưng tại mỗi thời điểm
        sequence = sequence.view(batch_size, time_steps, self.rnn_input_size)
        # sequence: [B, T, 256]

        rnn_out, _ = self.gru(sequence)
        # rnn_out: [B, T, 256]  (256 = 128 hidden x 2 hướng)

        # AdaptiveAvgPool1d cần input [B, Features, Time]
        pooled = rnn_out.permute(0, 2, 1)
        # pooled: [B, 256, T]
        pooled = self.temporal_pool(pooled).squeeze(-1)
        # pooled: [B, 256]

        logits = self.classifier(pooled)
        # logits: [B, 10]
        return logits


def build_crnn(num_classes: int = NUM_CLASSES) -> MusicGenreCRNN:
    """Khởi tạo mô hình CRNN."""
    return MusicGenreCRNN(num_classes=num_classes)


@torch.no_grad()
def verify_shape_flow(device: torch.device) -> None:
    """
    In luồng kích thước tensor qua từng giai đoạn (sanity check kiến trúc).
    """
    model = build_crnn().to(device)
    model.eval()

    x = torch.randn(2, 1, 128, 1292, device=device)
    print("\n--- KIỂM TRA LUỒNG SHAPE CRNN ---")
    print(f"Input           : {tuple(x.shape)}")

    cnn_out = model.cnn(x)
    print(f"Sau CNN         : {tuple(cnn_out.shape)}")

    batch_size, channels, freq, time_steps = cnn_out.shape
    sequence = cnn_out.permute(0, 3, 1, 2).contiguous()
    sequence = sequence.view(batch_size, time_steps, model.rnn_input_size)
    print(f"Sau Bridge      : {tuple(sequence.shape)}  # [B, Time, Features]")

    rnn_out, _ = model.gru(sequence)
    print(f"Sau BiGRU       : {tuple(rnn_out.shape)}")

    pooled = model.temporal_pool(rnn_out.permute(0, 2, 1)).squeeze(-1)
    print(f"Sau Pool + FC in: {tuple(pooled.shape)}")

    logits = model.classifier(pooled)
    print(f"Output logits   : {tuple(logits.shape)}")
    print("--- Shape flow OK ---\n")


def save_checkpoint(
    model: nn.Module,
    epoch: int,
    metrics: EpochMetrics,
    path: Path = CHECKPOINT_PATH,
) -> None:
    """Lưu trọng số CRNN tốt nhất kèm metadata."""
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
            "architecture": "crnn",
            "rnn_hidden_size": RNN_HIDDEN_SIZE,
            "rnn_num_layers": RNN_NUM_LAYERS,
        },
        path,
    )


def train_crnn(
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
) -> None:
    """Huấn luyện CRNN trên Source Domain (clean) và lưu checkpoint tốt nhất."""
    print("=" * 70)
    print("HUẤN LUYỆN BASELINE CRNN (CNN + BiGRU)")
    print("=" * 70)

    set_seed()
    device = get_device()

    bundle = build_dataloaders()
    train_loader = bundle.train_loader
    val_loader = bundle.val_loader

    print(f"\n[Số batch train/epoch]: {len(train_loader)}")
    print(f"[Số batch val/epoch]  : {len(val_loader)}")
    print(f"[Số epoch]              : {num_epochs}")
    print(f"[Learning rate]         : {learning_rate}")

    verify_shape_flow(device)

    model = build_crnn(num_classes=NUM_CLASSES)
    model = model.to(device)

    total_params = sum(param.numel() for param in model.parameters())
    print(f"[Tổng số tham số]       : {total_params:,}")

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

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
    print("HOÀN TẤT HUẤN LUYỆN CRNN")
    print("=" * 70)
    print(f"Thời gian tổng       : {total_time / 60:.1f} phút")
    print(f"Val Accuracy tốt nhất: {best_val_accuracy * 100:.2f}%")
    print(f"Val Loss tốt nhất    : {best_val_loss:.4f}")
    print(f"Checkpoint           : {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train_crnn()
