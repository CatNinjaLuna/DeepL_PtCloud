"""
reliability_curve_and_calibration_analysis.py

Probabilistic calibration and reliability analysis for point cloud
classifiers in industrial inspection.

This script loads a trained model checkpoint, runs inference on the
validation or test split, and computes:

    - Expected Calibration Error (ECE)
    - Maximum Calibration Error (MCE)
    - Reliability diagrams (histogram-style plots)
    - Risk-coverage curves (optional)

The outputs are CSV files with bin-wise statistics and publication-ready
plots for inclusion in the experimental section of the paper.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from industrial_pointcloud_data_preprocessing import (
    DataLoaderConfig,
    SCENARIO_PRESETS,
    build_dataloaders_for_scenario,
)
from model_zoo_pointcloud_networks import build_model


@dataclass
class CalibrationConfig:
    model_name: str
    dataset_type: str
    scenario_name: str
    num_classes: int
    checkpoint_path: str
    split: str = "test"
    n_bins: int = 15
    device: str = "cuda"
    output_dir: str = "calibration_analysis"


def _load_model(cfg: CalibrationConfig) -> torch.nn.Module:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_name, num_classes=cfg.num_classes)
    ckpt = torch.load(cfg.checkpoint_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _gather_logits_and_labels(
    cfg: CalibrationConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    loaders = build_dataloaders_for_scenario(
        scenario_name=cfg.scenario_name,
        dataset_type=cfg.dataset_type,
        root="data_root_placeholder",
        mapping_or_index_csv="index_mapping_placeholder.csv",
        loader_cfg=DataLoaderConfig(batch_size=64, num_workers=4, drop_last=False),
    )
    loader = loaders[cfg.split]
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = _load_model(cfg)

    logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for points, labels in loader:
        points = points.to(device)
        labels = labels.to(device)
        logits = model(points)
        logits_list.append(logits.cpu().numpy())
        labels_list.append(labels.cpu().numpy())

    logits_np = np.concatenate(logits_list)
    labels_np = np.concatenate(labels_list)
    return logits_np, labels_np


def compute_calibration_errors(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int,
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    probs = softmax_np(logits)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idxs = np.digitize(confidences, bin_edges[1:-1], right=True)

    bin_confidences = np.zeros(n_bins, dtype=np.float32)
    bin_accuracies = np.zeros(n_bins, dtype=np.float32)
    bin_counts = np.zeros(n_bins, dtype=np.int32)

    for b in range(n_bins):
        mask = bin_idxs == b
        if not np.any(mask):
            continue
        bin_confidences[b] = confidences[mask].mean()
        bin_accuracies[b] = correct[mask].mean()
        bin_counts[b] = mask.sum()

    total = len(labels)
    ece = float(
        np.sum(
            (bin_counts / total) * np.abs(bin_accuracies - bin_confidences)
        )
    )
    mce = float(np.max(np.abs(bin_accuracies - bin_confidences)))

    stats = {
        "bin_edges": bin_edges,
        "bin_confidences": bin_confidences,
        "bin_accuracies": bin_accuracies,
        "bin_counts": bin_counts,
    }
    return ece, mce, stats


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def plot_reliability_diagram(
    stats: Dict[str, np.ndarray],
    ece: float,
    mce: float,
    output_path: str,
) -> None:
    edges = stats["bin_edges"]
    conf = stats["bin_confidences"]
    acc = stats["bin_accuracies"]

    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.bar(centers, acc, width=1.0 / len(centers), alpha=0.5, align="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram (ECE={ece:.3f}, MCE={mce:.3f})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def compute_risk_coverage_curve(
    logits: np.ndarray,
    labels: np.ndarray,
    n_points: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    probs = softmax_np(logits)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float32)
    errors = 1.0 - correct

    thresholds = np.linspace(0.0, 1.0, n_points)
    risks = []
    coverages = []

    for t in thresholds:
        mask = confidences >= t
        if not np.any(mask):
            continue
        coverages.append(mask.mean())
        risks.append(errors[mask].mean())

    return np.array(coverages), np.array(risks)


def plot_risk_coverage(
    coverages: np.ndarray,
    risks: np.ndarray,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(coverages, risks, marker="o")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (error rate)")
    ax.set_title("Risk-Coverage Curve")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibration and reliability analysis for point cloud models."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset-type", type=str, default="modelnet40")
    parser.add_argument("--scenario", type=str, default="high_throughput")
    parser.add_argument("--num-classes", type=int, default=40)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--output-dir", type=str, default="calibration_analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CalibrationConfig(
        model_name=args.model,
        dataset_type=args.dataset_type,
        scenario_name=args.scenario,
        num_classes=args.num_classes,
        checkpoint_path=args.checkpoint,
        split=args.split,
        n_bins=args.n_bins,
        output_dir=args.output_dir,
    )
    os.makedirs(cfg.output_dir, exist_ok=True)

    logits, labels = _gather_logits_and_labels(cfg)
    ece, mce, stats = compute_calibration_errors(
        logits=logits,
        labels=labels,
        n_bins=cfg.n_bins,
    )

    # Save bin-wise statistics
    np.savez(
        os.path.join(cfg.output_dir, "calibration_bins.npz"),
        **stats,
        ece=ece,
        mce=mce,
    )
    with open(
        os.path.join(cfg.output_dir, "calibration_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"ece": ece, "mce": mce}, f, indent=2)

    plot_reliability_diagram(
        stats=stats,
        ece=ece,
        mce=mce,
        output_path=os.path.join(cfg.output_dir, "reliability_diagram.png"),
    )

    cov, risk = compute_risk_coverage_curve(logits, labels)
    np.savez(
        os.path.join(cfg.output_dir, "risk_coverage_curve.npz"),
        coverage=cov,
        risk=risk,
    )
    plot_risk_coverage(
        coverages=cov,
        risks=risk,
        output_path=os.path.join(cfg.output_dir, "risk_coverage_curve.png"),
    )


if __name__ == "__main__":
    main()
