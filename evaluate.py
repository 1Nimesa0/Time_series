"""
Module 4 - Đánh giá và trực quan hóa Domain Shift (In-domain vs Cross-domain).

Đánh giá baseline (supervised) và CoTMix (domain adaptation):
    - ResNet18          (checkpoints/best_baseline_resnet18.pth)
    - CRNN              (checkpoints/best_baseline_crnn.pth)
    - CoTMix-ResNet18   (checkpoints/best_cotmix_resnet18.pt)
    - CoTMix-CRNN       (checkpoints/best_cotmix_crnn.pt)

Cách chạy từ thư mục gốc dự án (D:\\Time Series):
    python evaluate.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader

from module1_preprocessing.config import RANDOM_SEED
from module2_dataset.dataset import build_dataloaders
from train_baseline import (
    CHECKPOINT_PATH as RESNET_CHECKPOINT_PATH,
    NUM_CLASSES,
    build_resnet18_baseline,
    get_device,
)
from train_crnn import CHECKPOINT_PATH as CRNN_CHECKPOINT_PATH, build_crnn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
COTMIX_ROOT = PROJECT_ROOT / "CoTMix"
if str(COTMIX_ROOT) not in sys.path:
    sys.path.insert(0, str(COTMIX_ROOT))
from cotmix_inference import (  # noqa: E402
    extract_cotmix_features,
    load_cotmix_checkpoint,
)
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_JSON_PATH = RESULTS_DIR / "evaluation_metrics.json"
COMPARISON_DIR = RESULTS_DIR / "comparison"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

COTMIX_RESNET_CHECKPOINT = CHECKPOINT_DIR / "best_cotmix_resnet18.pt"
COTMIX_CRNN_CHECKPOINT = CHECKPOINT_DIR / "best_cotmix_crnn.pt"

TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = RANDOM_SEED


@dataclass
class EvaluationResult:
    """Kết quả đánh giá trên một DataLoader."""

    environment: str
    accuracy: float
    predictions: np.ndarray
    labels: np.ndarray


@dataclass
class ModelEvaluationReport:
    """Báo cáo đầy đủ cho một mô hình."""

    name: str
    architecture: str
    checkpoint_path: Path
    checkpoint_meta: dict
    clean_result: EvaluationResult
    noisy_result: EvaluationResult
    domain_shift: float


def _load_checkpoint_file(checkpoint_path: Path, device: torch.device) -> dict:
    """Đọc file .pth với xử lý lỗi thống nhất."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}"
        )

    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"Lỗi khi đọc checkpoint: {exc}") from exc


def load_resnet18_model(
    checkpoint_path: Path = RESNET_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict]:
    """Nạp ResNet18 đã huấn luyện từ checkpoint."""
    if device is None:
        device = get_device()

    checkpoint = _load_checkpoint_file(checkpoint_path, device)
    model = build_resnet18_baseline(num_classes=NUM_CLASSES, pretrained=False)

    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except KeyError as exc:
        raise KeyError("Checkpoint ResNet18 thiếu 'model_state_dict'.") from exc

    model = model.to(device)
    model.eval()
    return model, checkpoint


def load_crnn_model(
    checkpoint_path: Path = CRNN_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict]:
    """Nạp CRNN đã huấn luyện từ checkpoint."""
    if device is None:
        device = get_device()

    checkpoint = _load_checkpoint_file(checkpoint_path, device)
    model = build_crnn(num_classes=NUM_CLASSES)

    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except KeyError as exc:
        raise KeyError("Checkpoint CRNN thiếu 'model_state_dict'.") from exc

    model = model.to(device)
    model.eval()
    return model, checkpoint


def load_model_by_architecture(
    architecture: str,
    device: torch.device,
) -> tuple[nn.Module, dict, Path]:
    """Chọn hàm nạp mô hình theo tên kiến trúc."""
    loaders: dict[str, tuple[Callable, Path]] = {
        "resnet18": (load_resnet18_model, RESNET_CHECKPOINT_PATH),
        "crnn": (load_crnn_model, CRNN_CHECKPOINT_PATH),
        "cotmix_resnet18": (
            lambda path, dev: load_cotmix_checkpoint("ResNet18", path, dev),
            COTMIX_RESNET_CHECKPOINT,
        ),
        "cotmix_crnn": (
            lambda path, dev: load_cotmix_checkpoint("CRNN", path, dev),
            COTMIX_CRNN_CHECKPOINT,
        ),
    }

    if architecture not in loaders:
        raise ValueError(f"Kiến trúc không hỗ trợ: {architecture}")

    loader_fn, checkpoint_path = loaders[architecture]
    model, checkpoint = loader_fn(checkpoint_path, device)
    return model, checkpoint, checkpoint_path


@torch.no_grad()
def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    environment_name: str,
) -> EvaluationResult:
    """Chạy suy luận trên DataLoader và tính Accuracy."""
    model.eval()
    all_predictions: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()
        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.numpy().tolist())

    predictions_array = np.array(all_predictions)
    labels_array = np.array(all_labels)
    accuracy = accuracy_score(labels_array, predictions_array)

    return EvaluationResult(
        environment=environment_name,
        accuracy=accuracy,
        predictions=predictions_array,
        labels=labels_array,
    )


def print_domain_shift_table(
    model_name: str,
    clean_result: EvaluationResult,
    noisy_result: EvaluationResult,
) -> float:
    """In bảng Domain Shift cho một mô hình."""
    shift = (clean_result.accuracy - noisy_result.accuracy) * 100.0

    print("\n" + "=" * 64)
    print(f"BẢNG DOMAIN SHIFT — {model_name}")
    print("=" * 64)
    print(f"{'Môi trường':<28} | {'Accuracy':>10} | {'Ghi chú'}")
    print("-" * 64)
    print(
        f"{'In-domain (Clean)':<28} | "
        f"{clean_result.accuracy * 100:>9.2f}% | Train & Test cùng Source"
    )
    print(
        f"{'Cross-domain (Noisy)':<28} | "
        f"{noisy_result.accuracy * 100:>9.2f}% | Train Source, Test Target"
    )
    print("-" * 64)
    print(f"{'Độ sụt giảm (Domain Shift)':<28} | {shift:>9.2f}% |")
    print("=" * 64)

    return shift


def print_models_comparison_table(reports: list[ModelEvaluationReport]) -> None:
    """In bảng so sánh trực tiếp giữa các mô hình."""
    print("\n" + "=" * 90)
    print("BẢNG SO SÁNH TẤT CẢ MÔ HÌNH")
    print("=" * 90)
    print(
        f"{'Mô hình':<18} | {'Val Acc':>8} | {'Test Clean':>11} | "
        f"{'Test Noisy':>11} | {'Domain Shift':>13}"
    )
    print("-" * 90)

    for report in reports:
        val_acc = report.checkpoint_meta.get("val_accuracy")
        val_str = f"{val_acc * 100:.2f}%" if val_acc is not None else "N/A"
        print(
            f"{report.name:<18} | {val_str:>8} | "
            f"{report.clean_result.accuracy * 100:>10.2f}% | "
            f"{report.noisy_result.accuracy * 100:>10.2f}% | "
            f"{report.domain_shift:>12.2f}%"
        )

    print("=" * 90)


def plot_single_confusion_matrix(
    model_name: str,
    result: EvaluationResult,
    domain_label: str,
    class_names: list[str],
    save_path: Path,
) -> None:
    """Vẽ một Confusion Matrix riêng (Clean hoặc Noisy)."""
    cm = confusion_matrix(result.labels, result.predictions)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar=True,
    )
    ax.set_title(
        f"{model_name} — {domain_label}\nAccuracy = {result.accuracy * 100:.2f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (True)")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Đã lưu] {save_path.name}: {save_path}")


def plot_confusion_matrices_separate(
    model_name: str,
    architecture: str,
    clean_result: EvaluationResult,
    noisy_result: EvaluationResult,
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Lưu 2 file Confusion Matrix riêng: clean và noisy."""
    plot_single_confusion_matrix(
        model_name=model_name,
        result=clean_result,
        domain_label="In-domain (Clean)",
        class_names=class_names,
        save_path=output_dir / f"confusion_matrix_{architecture}_clean.png",
    )
    plot_single_confusion_matrix(
        model_name=model_name,
        result=noisy_result,
        domain_label="Cross-domain (Noisy)",
        class_names=class_names,
        save_path=output_dir / f"confusion_matrix_{architecture}_noisy.png",
    )


def plot_single_model_accuracy_bar(
    report: ModelEvaluationReport,
    save_path: Path,
) -> None:
    """Biểu đồ cột Clean vs Noisy cho một mô hình."""
    labels = ["Test Clean\n(In-domain)", "Test Noisy\n(Cross-domain)"]
    scores = [
        report.clean_result.accuracy * 100,
        report.noisy_result.accuracy * 100,
    ]
    colors = ["#1f77b4", "#d62728"]

    fig, ax = plt.subplots(figsize=(7, 6))
    bars = ax.bar(labels, scores, color=colors, width=0.55)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        f"{report.name} — So sánh In-domain vs Cross-domain",
        fontweight="bold",
    )
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.annotate(
        f"Domain Shift: {report.domain_shift:.1f}%",
        xy=(0.5, 0.02),
        xycoords="axes fraction",
        ha="center",
        fontsize=10,
        style="italic",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Đã lưu] {save_path.name}: {save_path}")


@torch.no_grad()
def extract_resnet_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất vector 512-D từ ResNet18 (trước lớp fc)."""
    model.eval()
    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        x = torch.flatten(x, 1)

        features_list.append(x.cpu().numpy())
        labels_list.extend(labels.numpy().tolist())

    return np.concatenate(features_list, axis=0), np.array(labels_list)


@torch.no_grad()
def extract_crnn_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất vector 256-D từ CRNN (sau GRU, trước lớp phân loại)."""
    model.eval()
    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        cnn_out = model.cnn(images)
        batch_size = cnn_out.size(0)
        time_steps = cnn_out.size(3)

        sequence = cnn_out.permute(0, 3, 1, 2).contiguous()
        sequence = sequence.view(batch_size, time_steps, model.rnn_input_size)

        rnn_out, _ = model.gru(sequence)
        pooled = model.temporal_pool(rnn_out.permute(0, 2, 1)).squeeze(-1)

        features_list.append(pooled.cpu().numpy())
        labels_list.extend(labels.numpy().tolist())

    return np.concatenate(features_list, axis=0), np.array(labels_list)


def collect_domain_features(
    architecture: str,
    model: nn.Module,
    clean_loader: DataLoader,
    noisy_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Thu thập feature vector từ clean và noisy theo kiến trúc mô hình."""
    extractors = {
        "resnet18": extract_resnet_features,
        "crnn": extract_crnn_features,
        "cotmix_resnet18": extract_cotmix_features,
        "cotmix_crnn": extract_cotmix_features,
    }

    if architecture not in extractors:
        raise ValueError(f"Không có extractor cho kiến trúc: {architecture}")

    extract_fn = extractors[architecture]
    clean_features, _ = extract_fn(model, clean_loader, device)
    noisy_features, _ = extract_fn(model, noisy_loader, device)

    features = np.concatenate([clean_features, noisy_features], axis=0)
    domain_labels = np.concatenate([
        np.zeros(len(clean_features), dtype=np.int64),
        np.ones(len(noisy_features), dtype=np.int64),
    ])
    return features, domain_labels


def plot_tsne_domain_shift(
    model_name: str,
    features: np.ndarray,
    domain_labels: np.ndarray,
    save_path: Path,
) -> None:
    """Giảm chiều bằng t-SNE và vẽ scatter plot Clean vs Noisy."""
    print(f"\n[Đang chạy t-SNE] {model_name} — {features.shape[1]}D -> 2D ...")

    perplexity = min(TSNE_PERPLEXITY, max(5, len(features) // 4))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=TSNE_RANDOM_STATE,
        init="pca",
        learning_rate="auto",
    )
    features_2d = tsne.fit_transform(features)

    clean_mask = domain_labels == 0
    noisy_mask = domain_labels == 1

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        features_2d[clean_mask, 0],
        features_2d[clean_mask, 1],
        c="#1f77b4",
        label="Clean (Source Domain)",
        alpha=0.7,
        s=40,
        edgecolors="white",
        linewidths=0.3,
    )
    ax.scatter(
        features_2d[noisy_mask, 0],
        features_2d[noisy_mask, 1],
        c="#d62728",
        label="Noisy (Target Domain)",
        alpha=0.7,
        s=40,
        edgecolors="white",
        linewidths=0.3,
    )

    ax.set_title(
        f"t-SNE Domain Shift — {model_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("t-SNE chiều 1")
    ax.set_ylabel("t-SNE chiều 2")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Đã lưu] t-SNE ({model_name}): {save_path}")


def plot_comparison_charts_separate(
    reports: list[ModelEvaluationReport],
    output_dir: Path = COMPARISON_DIR,
    filename_prefix: str = "",
) -> None:
    """
    Lưu từng biểu đồ so sánh mô hình thành file riêng:
        - comparison_test_clean.png
        - comparison_test_noisy.png
        - comparison_domain_shift.png
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = [report.name for report in reports]

    chart_specs = [
        (
            f"{filename_prefix}comparison_test_clean.png",
            [report.clean_result.accuracy * 100 for report in reports],
            "Test Clean (In-domain)",
            "#1f77b4",
        ),
        (
            f"{filename_prefix}comparison_test_noisy.png",
            [report.noisy_result.accuracy * 100 for report in reports],
            "Test Noisy (Cross-domain)",
            "#d62728",
        ),
        (
            f"{filename_prefix}comparison_domain_shift.png",
            [report.domain_shift for report in reports],
            "Domain Shift (%)",
            "#ff7f0e",
        ),
    ]

    for filename, values, ylabel, color in chart_specs:
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(model_names, values, color=color, width=0.5)

        ax.set_ylabel(ylabel)
        ax.set_title(f"So sánh mô hình — {ylabel}", fontweight="bold")
        if "Shift" not in ylabel:
            ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
            )

        save_path = output_dir / filename
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Đã lưu] {filename}: {save_path}")


def evaluate_single_model(
    architecture: str,
    display_name: str,
    device: torch.device,
    test_clean_loader: DataLoader,
    test_noisy_loader: DataLoader,
    class_names: list[str],
) -> ModelEvaluationReport | None:
    """Đánh giá đầy đủ một mô hình: metrics, confusion matrix, t-SNE."""
    try:
        model, checkpoint, checkpoint_path = load_model_by_architecture(
            architecture, device
        )
    except (FileNotFoundError, RuntimeError, KeyError, ValueError) as exc:
        print(f"\n[BỎ QUA] {display_name}: {exc}")
        return None

    print(
        f"\n[{display_name}] Epoch {checkpoint.get('epoch', 'N/A')} | "
        f"Val Acc lúc train: {checkpoint.get('val_accuracy', 0) * 100:.2f}%"
    )

    print(f"[{display_name}] Đang đánh giá test_clean_loader ...")
    clean_result = run_evaluation(
        model, test_clean_loader, device, "In-domain (Clean)"
    )

    print(f"[{display_name}] Đang đánh giá test_noisy_loader ...")
    noisy_result = run_evaluation(
        model, test_noisy_loader, device, "Cross-domain (Noisy)"
    )

    domain_shift = print_domain_shift_table(
        display_name, clean_result, noisy_result
    )

    report = ModelEvaluationReport(
        name=display_name,
        architecture=architecture,
        checkpoint_path=checkpoint_path,
        checkpoint_meta=checkpoint,
        clean_result=clean_result,
        noisy_result=noisy_result,
        domain_shift=domain_shift,
    )

    model_output_dir = RESULTS_DIR / architecture

    try:
        plot_confusion_matrices_separate(
            display_name,
            architecture,
            clean_result,
            noisy_result,
            class_names,
            model_output_dir,
        )
        plot_single_model_accuracy_bar(
            report,
            model_output_dir / f"accuracy_bar_{architecture}.png",
        )
    except Exception as exc:
        print(f"[CẢNH BÁO] Không thể vẽ biểu đồ ({display_name}): {exc}")

    try:
        features, domain_labels = collect_domain_features(
            architecture,
            model,
            test_clean_loader,
            test_noisy_loader,
            device,
        )
        plot_tsne_domain_shift(
            display_name,
            features,
            domain_labels,
            model_output_dir / f"tsne_domain_shift_{architecture}.png",
        )
    except Exception as exc:
        print(f"[CẢNH BÁO] Không thể vẽ t-SNE ({display_name}): {exc}")

    return report


def save_metrics_json(
    reports: list[ModelEvaluationReport],
    save_path: Path = METRICS_JSON_PATH,
) -> None:
    """Lưu kết quả đánh giá của tất cả mô hình ra JSON."""
    metrics = {
        "models": [
            {
                "name": report.name,
                "architecture": report.architecture,
                "checkpoint": str(report.checkpoint_path),
                "checkpoint_epoch": report.checkpoint_meta.get("epoch"),
                "val_accuracy_at_train": report.checkpoint_meta.get("val_accuracy"),
                "in_domain_clean_accuracy": report.clean_result.accuracy,
                "cross_domain_noisy_accuracy": report.noisy_result.accuracy,
                "domain_shift_percent": report.domain_shift,
            }
            for report in reports
        ]
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    print(f"\n[Đã lưu] Metrics JSON: {save_path}")


def main() -> None:
    """Pipeline đánh giá baseline + CoTMix và so sánh kết quả."""
    print("=" * 70)
    print("MODULE 4: ĐÁNH GIÁ & SO SÁNH MÔ HÌNH (BASELINE + CoTMix)")
    print("=" * 70)

    device = get_device()

    try:
        bundle = build_dataloaders()
        test_clean_loader = bundle.test_clean_loader
        test_noisy_loader = bundle.test_noisy_loader
        class_names = [bundle.idx_to_genre[i] for i in range(len(bundle.idx_to_genre))]
    except Exception as exc:
        print(f"\n[LỖI] Không thể khởi tạo DataLoader: {exc}")
        sys.exit(1)

    model_specs = [
        ("resnet18", "ResNet18"),
        ("crnn", "CRNN"),
        ("cotmix_resnet18", "CoTMix-ResNet18"),
        ("cotmix_crnn", "CoTMix-CRNN"),
    ]

    reports: list[ModelEvaluationReport] = []
    for architecture, display_name in model_specs:
        report = evaluate_single_model(
            architecture=architecture,
            display_name=display_name,
            device=device,
            test_clean_loader=test_clean_loader,
            test_noisy_loader=test_noisy_loader,
            class_names=class_names,
        )
        if report is not None:
            reports.append(report)

    if not reports:
        print("\n[LỖI] Không đánh giá được mô hình nào. Kiểm tra thư mục checkpoints/.")
        sys.exit(1)

    baseline_reports = [r for r in reports if not r.architecture.startswith("cotmix")]
    cotmix_reports = [r for r in reports if r.architecture.startswith("cotmix")]

    if len(reports) >= 2:
        print_models_comparison_table(reports)

    try:
        if baseline_reports:
            plot_comparison_charts_separate(baseline_reports, filename_prefix="baseline_")
        if cotmix_reports:
            plot_comparison_charts_separate(cotmix_reports, filename_prefix="cotmix_")
        if len(reports) >= 2:
            plot_comparison_charts_separate(reports, filename_prefix="all_")
    except Exception as exc:
        print(f"\n[CẢNH BÁO] Không thể vẽ biểu đồ so sánh: {exc}")

    try:
        save_metrics_json(reports)
    except Exception as exc:
        print(f"\n[CẢNH BÁO] Không thể lưu metrics JSON: {exc}")

    print("\nHoàn tất Module 4!")


if __name__ == "__main__":
    main()
