"""
training_evaluation_benchmark_runner.py

End-to-end training and accuracy benchmarking pipeline for the
industrial point cloud inspection scenario.

This script ties together:
    - industrial_pointcloud_data_preprocessing
    - model_zoo_pointcloud_networks

and implements unified training loops, metric computation (OA, mAcc),
and evaluation for both synthetic (ModelNet40) and industrial datasets.

It is designed to be used as the "primary experiment driver" referenced
in the Experimental Results section of the manuscript.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from industrial_pointcloud_data_preprocessing import (
    DataLoaderConfig,
    SCENARIO_PRESETS,
    build_dataloaders_for_scenario,
)
from model_zoo_pointcloud_networks import build_model


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def overall_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean())


def per_class_accuracy(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    accs = []
    for c in range(num_classes):
        mask = labels == c
        if not mask.any():
            continue
        accs.append((preds[mask] == labels[mask]).mean())
    return float(np.mean(accs)) if accs else 0.0


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    model_name: str
    dataset_type: str
    scenario_name: str
    num_classes: int
    epochs: int = 250
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    device: str = "cuda"
    log_interval: int = 10
    output_dir: str = "benchmark_runs"
    random_seed: int = 42


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    cfg: TrainConfig,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch_idx, (points, labels) in enumerate(loader):
        points = points.to(device)  # (B, N, 3)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(points)
        loss = F.cross_entropy(
            logits,
            labels,
            label_smoothing=cfg.label_smoothing,
        )
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        if batch_idx % cfg.log_interval == 0:
            print(
                f"[Train] Epoch {epoch} Batch {batch_idx}/{len(loader)} "
                f"Loss {loss.item():.4f}"
            )

    all_preds_np = np.concatenate(all_preds)
    all_labels_np = np.concatenate(all_labels)
    oa = overall_accuracy(all_preds_np, all_labels_np)
    macc = per_class_accuracy(all_preds_np, all_labels_np, cfg.num_classes)
    avg_loss = total_loss / len(all_labels_np)
    return {"loss": avg_loss, "oa": oa, "macc": macc}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Dict[str, float]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)
        logits = model(points)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds_np = np.concatenate(all_preds)
    all_labels_np = np.concatenate(all_labels)
    oa = overall_accuracy(all_preds_np, all_labels_np)
    macc = per_class_accuracy(all_preds_np, all_labels_np, num_classes)
    return {"oa": oa, "macc": macc}


# ---------------------------------------------------------------------------
# High-level runner
# ---------------------------------------------------------------------------


def run_training(cfg: TrainConfig) -> Dict[str, object]:
    set_seed(cfg.random_seed)
    scenario = SCENARIO_PRESETS[cfg.scenario_name]
    print(f"Running training for model={cfg.model_name} scenario={scenario.name}")

    loaders = build_dataloaders_for_scenario(
        scenario_name=cfg.scenario_name,
        dataset_type=cfg.dataset_type,
        root="data_root_placeholder",
        mapping_or_index_csv="index_mapping_placeholder.csv",
        loader_cfg=DataLoaderConfig(
            batch_size=32 if cfg.model_name != "point_transformer" else 16,
            num_workers=4,
        ),
    )

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_name, num_classes=cfg.num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-5
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    best_val_oa = 0.0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            cfg=cfg,
        )
        val_stats = evaluate(
            model=model,
            loader=loaders["val"],
            device=device,
            num_classes=cfg.num_classes,
        )
        scheduler.step()

        stats = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        history.append(stats)
        print(
            f"[Epoch {epoch}] "
            f"Train loss={train_stats['loss']:.4f} OA={train_stats['oa']:.4f} "
            f"Val OA={val_stats['oa']:.4f} mAcc={val_stats['macc']:.4f}"
        )

        if val_stats["oa"] > best_val_oa:
            best_val_oa = val_stats["oa"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "cfg": asdict(cfg),
                    "epoch": epoch,
                    "val_stats": val_stats,
                },
                os.path.join(
                    cfg.output_dir,
                    f"best_{cfg.model_name}_{cfg.scenario_name}.pth",
                ),
            )

    # Final test evaluation
    best_ckpt_path = os.path.join(
        cfg.output_dir,
        f"best_{cfg.model_name}_{cfg.scenario_name}.pth",
    )
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    test_stats = evaluate(
        model=model,
        loader=loaders["test"],
        device=device,
        num_classes=cfg.num_classes,
    )

    with open(
        os.path.join(
            cfg.output_dir,
            f"history_{cfg.model_name}_{cfg.scenario_name}.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(history, f, indent=2)

    summary = {
        "config": asdict(cfg),
        "best_val_oa": best_val_oa,
        "test_stats": test_stats,
    }
    with open(
        os.path.join(
            cfg.output_dir,
            f"summary_{cfg.model_name}_{cfg.scenario_name}.json",
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Training and accuracy benchmarking runner."
    )
    p.add_argument("--model", type=str, required=True, help="Model name")
    p.add_argument("--dataset-type", type=str, default="modelnet40")
    p.add_argument(
        "--scenario",
        type=str,
        choices=list(SCENARIO_PRESETS.keys()),
        default="high_throughput",
    )
    p.add_argument("--num-classes", type=int, default=40)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--output-dir", type=str, default="benchmark_runs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        model_name=args.model,
        dataset_type=args.dataset_type,
        scenario_name=args.scenario,
        num_classes=args.num_classes,
        output_dir=args.output_dir,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
