"""
hyperparameter_search_and_ablation_runner.py

Hyper-parameter search and ablation study driver for the industrial
point cloud inspection benchmark.

This script repeatedly calls the main training routine from
`training_evaluation_benchmark_runner.py` with different
hyper-parameter settings, logs validation / test metrics, and writes
out a consolidated CSV file that can be used for:

    - Selecting the final operating point (best configuration)
    - Reporting ablation results in the paper (Table of LR, label
      smoothing, weight decay, etc.)
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List

from training_evaluation_benchmark_runner import TrainConfig, run_training


@dataclass
class SearchSpace:
    learning_rates: Iterable[float]
    weight_decays: Iterable[float]
    label_smoothings: Iterable[float]
    seeds: Iterable[int]


@dataclass
class SearchConfig:
    model_name: str
    dataset_type: str
    scenario_name: str
    num_classes: int
    base_epochs: int = 150
    output_dir: str = "hyperparam_search_runs"


def run_hyperparameter_search(
    search_cfg: SearchConfig,
    space: SearchSpace,
    results_csv: str = "hyperparam_search_results.csv",
) -> List[Dict[str, object]]:
    os.makedirs(search_cfg.output_dir, exist_ok=True)
    results: List[Dict[str, object]] = []

    for lr in space.learning_rates:
        for wd in space.weight_decays:
            for ls in space.label_smoothings:
                for seed in space.seeds:
                    cfg = TrainConfig(
                        model_name=search_cfg.model_name,
                        dataset_type=search_cfg.dataset_type,
                        scenario_name=search_cfg.scenario_name,
                        num_classes=search_cfg.num_classes,
                        epochs=search_cfg.base_epochs,
                        lr=lr,
                        weight_decay=wd,
                        label_smoothing=ls,
                        output_dir=search_cfg.output_dir,
                        random_seed=seed,
                    )
                    print(
                        f"[Search] lr={lr:.1e}, wd={wd:.1e}, "
                        f"label_smoothing={ls:.2f}, seed={seed}"
                    )
                    summary = run_training(cfg)
                    row = {
                        "model_name": search_cfg.model_name,
                        "scenario_name": search_cfg.scenario_name,
                        "dataset_type": search_cfg.dataset_type,
                        "num_classes": search_cfg.num_classes,
                        "lr": lr,
                        "weight_decay": wd,
                        "label_smoothing": ls,
                        "seed": seed,
                        "best_val_oa": summary["best_val_oa"],
                        "test_oa": summary["test_stats"]["oa"],
                        "test_macc": summary["test_stats"]["macc"],
                    }
                    results.append(row)

    # Write results to CSV
    with open(
        os.path.join(search_cfg.output_dir, results_csv),
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model_name",
                "scenario_name",
                "dataset_type",
                "num_classes",
                "lr",
                "weight_decay",
                "label_smoothing",
                "seed",
                "best_val_oa",
                "test_oa",
                "test_macc",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hyper-parameter search and ablation runner."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset-type", type=str, default="modelnet40")
    parser.add_argument("--scenario", type=str, default="high_throughput")
    parser.add_argument("--num-classes", type=int, default=40)
    parser.add_argument("--output-dir", type=str, default="hyperparam_search_runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    search_cfg = SearchConfig(
        model_name=args.model,
        dataset_type=args.dataset_type,
        scenario_name=args.scenario,
        num_classes=args.num_classes,
        output_dir=args.output_dir,
    )
    space = SearchSpace(
        learning_rates=[5e-4, 1e-3, 2e-3],
        weight_decays=[5e-5, 1e-4, 5e-4],
        label_smoothings=[0.0, 0.1, 0.2],
        seeds=[42, 123],
    )
    run_hyperparameter_search(search_cfg, space)


if __name__ == "__main__":
    main()
