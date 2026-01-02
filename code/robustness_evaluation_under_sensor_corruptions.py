"""
robustness_evaluation_under_sensor_corruptions.py

Robustness benchmarking of deep learning-based point cloud models under
synthetic sensor corruptions for industrial quality inspection.

This script evaluates a trained classifier under a family of controlled
corruptions applied at test time, such as:
    - additional Gaussian jitter
    - random point dropout
    - global rotations
    - local occlusion spheres

The output is a CSV table summarizing OA / mAcc as a function of
corruption type and severity level, which can be directly used in the
"robustness analysis" subsection of the experimental results.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from industrial_pointcloud_data_preprocessing import (
    DataLoaderConfig,
    SCENARIO_PRESETS,
    build_dataloaders_for_scenario,
    random_jitter,
    random_point_dropout,
    random_rotation_z,
    random_occlusion_sphere,
)
from model_zoo_pointcloud_networks import build_model
from training_evaluation_benchmark_runner import (
    overall_accuracy,
    per_class_accuracy,
)


@dataclass
class RobustnessConfig:
    model_name: str
    dataset_type: str
    scenario_name: str
    num_classes: int
    checkpoint_path: str
    output_csv: str = "robustness_under_corruptions.csv"
    device: str = "cuda"
    severities: Tuple[int, ...] = (1, 2, 3, 4, 5)


def _load_model(cfg: RobustnessConfig) -> nn.Module:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_name, num_classes=cfg.num_classes)
    ckpt = torch.load(cfg.checkpoint_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _apply_corruption(points: np.ndarray, corruption: str, severity: int) -> np.ndarray:
    """
    Apply a specific corruption with a discrete severity level in [1, 5].
    Points are expected in shape (B, N, 3).
    """
    B, N, C = points.shape
    assert C == 3
    out = points.copy()

    if corruption == "gaussian_jitter":
        sigma = 0.005 * severity
        clip = 0.02 * severity
        for b in range(B):
            out[b] = random_jitter(out[b], sigma=sigma, clip=clip)
    elif corruption == "point_dropout":
        max_ratio = 0.05 * severity
        for b in range(B):
            out[b] = random_point_dropout(out[b], max_dropout_ratio=max_ratio)
    elif corruption == "global_rotation":
        # apply one shared rotation per sample
        for b in range(B):
            out[b] = random_rotation_z(out[b])
    elif corruption == "local_occlusion":
        radius_ratio = 0.05 * severity
        for b in range(B):
            out[b] = random_occlusion_sphere(out[b], max_radius_ratio=radius_ratio)
    else:
        raise ValueError(f"Unknown corruption={corruption}")

    return out


@torch.no_grad()
def evaluate_under_corruptions(cfg: RobustnessConfig) -> List[Dict[str, object]]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders_for_scenario(
        scenario_name=cfg.scenario_name,
        dataset_type=cfg.dataset_type,
        root="data_root_placeholder",
        mapping_or_index_csv="index_mapping_placeholder.csv",
        loader_cfg=DataLoaderConfig(batch_size=32, num_workers=4, drop_last=False),
    )
    test_loader = loaders["test"]

    model = _load_model(cfg)

    corruption_types = [
        "gaussian_jitter",
        "point_dropout",
        "global_rotation",
        "local_occlusion",
    ]

    results: List[Dict[str, object]] = []

    for corruption in corruption_types:
        for severity in cfg.severities:
            all_preds: List[int] = []
            all_labels: List[int] = []

            for points, labels in test_loader:
                points_np = points.numpy()  # (B, N, 3)
                corrupted_np = _apply_corruption(points_np, corruption, severity)
                corrupted = torch.from_numpy(corrupted_np).to(device)
                labels = labels.to(device)

                logits = model(corrupted)
                preds = logits.argmax(dim=1)

                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

            preds_np = np.concatenate(all_preds)
            labels_np = np.concatenate(all_labels)
            oa = overall_accuracy(preds_np, labels_np)
            macc = per_class_accuracy(preds_np, labels_np, cfg.num_classes)

            results.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "oa": oa,
                    "macc": macc,
                }
            )
            print(
                f"[Robustness] corruption={corruption:16s} "
                f"severity={severity} OA={oa:.4f} mAcc={macc:.4f}"
            )

    # Save results to CSV
    os.makedirs(os.path.dirname(cfg.output_csv) or ".", exist_ok=True)
    with open(cfg.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["corruption", "severity", "oa", "macc"],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robustness evaluation under synthetic sensor corruptions."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset-type", type=str, default="modelnet40")
    parser.add_argument("--scenario", type=str, default="high_throughput")
    parser.add_argument("--num-classes", type=int, default=40)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output-csv",
        type=str,
        default="robustness_under_corruptions.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RobustnessConfig(
        model_name=args.model,
        dataset_type=args.dataset_type,
        scenario_name=args.scenario,
        num_classes=args.num_classes,
        checkpoint_path=args.checkpoint,
        output_csv=args.output_csv,
    )
    evaluate_under_corruptions(cfg)


if __name__ == "__main__":
    main()
