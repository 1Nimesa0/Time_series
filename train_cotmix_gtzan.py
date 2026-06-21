"""
Huấn luyện CoTMix với backbone 2D (ResNet18, CRNN) trên GTZAN clean -> noisy.

Cách chạy từ thư mục gốc dự án:
    python export_cotmix_gtzan.py
    python train_cotmix_gtzan.py --device cuda:0
    python train_cotmix_gtzan.py --backbone ResNet18 --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
COTMIX_ROOT = PROJECT_ROOT / "CoTMix"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

BACKBONES = ("ResNet18", "CRNN")
BACKBONE_BATCH_SIZES = {
    "ResNet18": 32,
    "CRNN": 8,  # CoTMix chạy 4 forward/step — cần batch nhỏ hơn trên GPU 8GB
}


def _ensure_cotmix_data() -> None:
    data_dir = COTMIX_ROOT / "data" / "GTZAN"
    required = [f"train_0.pt", f"test_0.pt", f"train_1.pt", f"test_1.pt"]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        print("[INFO] Chưa có dữ liệu CoTMix — đang chạy export_cotmix_gtzan.py ...")
        from export_cotmix_gtzan import export_all

        export_all()


def _find_latest_checkpoint(backbone: str) -> Path | None:
    logs_root = COTMIX_ROOT / "experiments_logs" / "GTZAN_cotmix"
    if not logs_root.exists():
        return None

    candidates: list[Path] = []
    for run_dir in logs_root.iterdir():
        if not run_dir.is_dir():
            continue
        for scenario_dir in run_dir.iterdir():
            if not scenario_dir.is_dir() or "_to_" not in scenario_dir.name:
                continue
            ckpt = scenario_dir / "checkpoint.pt"
            if ckpt.exists() and backbone.lower() in run_dir.name.lower():
                candidates.append(ckpt)

    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _copy_checkpoint(backbone: str, source: Path) -> Path:
    import pandas as pd

    dest = CHECKPOINT_DIR / f"best_cotmix_{backbone.lower()}.pt"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    payload = torch.load(source, weights_only=False)
    scores_path = source.parent / "scores.xlsx"
    if scores_path.exists():
        scores = pd.read_excel(scores_path)
        if not scores.empty and "acc" in scores.columns:
            payload["target_test_accuracy"] = float(scores["acc"].iloc[0]) / 100.0

    torch.save(payload, dest)
    return dest


def train_one_backbone(
    backbone: str,
    device: str,
    num_runs: int,
    batch_size: int | None = None,
) -> Path:
    import gc
    import os

    sys.path.insert(0, str(COTMIX_ROOT))
    original_cwd = os.getcwd()
    os.chdir(COTMIX_ROOT)

    try:
        import wandb
        from trainer import cross_domain_trainer

        from argparse import Namespace

        if batch_size is None:
            batch_size = BACKBONE_BATCH_SIZES.get(backbone, 32)

        args_obj = Namespace(
            da_method="CoTMix",
            dataset="GTZAN",
            backbone=backbone,
            save_dir="experiments_logs",
            experiment_description="GTZAN_cotmix",
            run_description=f"cotmix_{backbone.lower()}",
            sweep_project="cotmix_gtzan",
            data_path="./data/",
            num_runs=num_runs,
            device=device,
            is_sweep=False,
            num_sweeps=1,
        )

        print("\n" + "=" * 70)
        print(f"CoTMix + {backbone} | device={device} | batch_size={batch_size}")
        print("=" * 70)

        trainer = cross_domain_trainer(args_obj)
        trainer.default_hparams["batch_size"] = batch_size
        trainer.train()
    finally:
        os.chdir(original_cwd)
        try:
            import wandb

            wandb.finish()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ckpt = _find_latest_checkpoint(backbone)
    if ckpt is None:
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint CoTMix cho backbone {backbone}."
        )

    dest = _copy_checkpoint(backbone, ckpt)
    print(f"[Đã lưu] {dest}")
    return dest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện CoTMix GTZAN (2D backbone)")
    parser.add_argument(
        "--backbone",
        choices=[*BACKBONES, "all"],
        default="all",
        help="Backbone CoTMix: ResNet18, CRNN hoặc all",
    )
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--num_runs", default=1, type=int)
    parser.add_argument(
        "--batch_size",
        default=None,
        type=int,
        help="Ghi đè batch size (mặc định: ResNet18=32, CRNN=8)",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _ensure_cotmix_data()
    args = parse_args()
    backbones = BACKBONES if args.backbone == "all" else (args.backbone,)

    saved: list[Path] = []
    for backbone in backbones:
        saved.append(
            train_one_backbone(
                backbone,
                args.device,
                args.num_runs,
                batch_size=args.batch_size,
            )
        )

    print("\n" + "=" * 70)
    print("HOÀN TẤT HUẤN LUYỆN CoTMix")
    print("=" * 70)
    for path in saved:
        print(f"  {path}")


if __name__ == "__main__":
    main()
