"""
result_aggregation_and_latex_table_export.py

Result aggregation and LaTeX table generator for the industrial
point cloud inspection benchmark.

This utility script collects outputs from different experimental
modules, including:

    - Training histories and summaries
    - Efficiency benchmarks
    - Robustness under corruptions
    - Hyper-parameter search logs

and consolidates them into clean CSV / LaTeX tables suitable for
direct inclusion in the manuscript.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd


def _load_jsons(pattern: str) -> List[Dict]:
    paths = sorted(glob.glob(pattern))
    records: List[Dict] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            obj["_source_path"] = p
            records.append(obj)
    return records


def aggregate_training_summaries(summary_dir: str) -> pd.DataFrame:
    """
    Aggregate training summaries produced by training_evaluation_benchmark_runner.py.

    Each summary JSON is expected to contain:
        {
            "config": {...},
            "best_val_oa": float,
            "test_stats": {"oa": ..., "macc": ...}
        }
    """
    records = _load_jsons(os.path.join(summary_dir, "summary_*.json"))
    rows: List[Dict] = []
    for rec in records:
        cfg = rec.get("config", {})
        test_stats = rec.get("test_stats", {})
        row = {
            "model_name": cfg.get("model_name"),
            "scenario_name": cfg.get("scenario_name"),
            "dataset_type": cfg.get("dataset_type"),
            "num_classes": cfg.get("num_classes"),
            "epochs": cfg.get("epochs"),
            "lr": cfg.get("lr"),
            "weight_decay": cfg.get("weight_decay"),
            "label_smoothing": cfg.get("label_smoothing"),
            "best_val_oa": rec.get("best_val_oa"),
            "test_oa": test_stats.get("oa"),
            "test_macc": test_stats.get("macc"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_efficiency_results(eff_dir: str) -> pd.DataFrame:
    """
    Aggregate efficiency benchmarks (GFLOPs, latency, memory, throughput).
    """
    records = _load_jsons(os.path.join(eff_dir, "efficiency_*.json"))
    rows: List[Dict] = []
    for rec in records:
        cfg = rec.get("config", {})
        for r in rec.get("results", []):
            row = {
                "model_name": cfg.get("model_name"),
                "num_classes": cfg.get("num_classes"),
                **r,
            }
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_hyperparam_search(search_dir: str) -> pd.DataFrame:
    """
    Aggregate hyper-parameter search results CSVs.
    """
    csv_paths = sorted(
        glob.glob(os.path.join(search_dir, "hyperparam_search_results*.csv"))
    )
    frames = []
    for p in csv_paths:
        frames.append(pd.read_csv(p))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def aggregate_robustness(robust_csv: str) -> pd.DataFrame:
    if not os.path.exists(robust_csv):
        return pd.DataFrame()
    return pd.read_csv(robust_csv)


def df_to_latex_table(
    df: pd.DataFrame,
    cols: List[str],
    caption: str,
    label: str,
    float_format: str = "%.3f",
) -> str:
    """
    Convert a DataFrame into a LaTeX tabular environment string.

    Only selected columns are included, and basic formatting is applied.
    """
    sub = df[cols].copy()
    latex = sub.to_latex(
        index=False,
        float_format=lambda x: float_format % x,
        escape=True,
        caption=caption,
        label=label,
    )
    return latex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate experimental results and export LaTeX tables."
    )
    parser.add_argument("--summary-dir", type=str, default="benchmark_runs")
    parser.add_argument("--eff-dir", type=str, default="efficiency_benchmarks")
    parser.add_argument("--search-dir", type=str, default="hyperparam_search_runs")
    parser.add_argument(
        "--robustness-csv",
        type=str,
        default="robustness_under_corruptions.csv",
    )
    parser.add_argument(
        "--output-dir", type=str, default="aggregated_results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df_train = aggregate_training_summaries(args.summary_dir)
    if not df_train.empty:
        df_train.to_csv(
            os.path.join(args.output_dir, "training_summary_agg.csv"),
            index=False,
        )
        latex_main = df_to_latex_table(
            df_train,
            cols=[
                "model_name",
                "scenario_name",
                "test_oa",
                "test_macc",
            ],
            caption="Overall accuracy and mean class accuracy across models and scenarios.",
            label="tab:main_results",
        )
        with open(
            os.path.join(args.output_dir, "table_main_results.tex"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(latex_main)

    df_eff = aggregate_efficiency_results(args.eff_dir)
    if not df_eff.empty:
        df_eff.to_csv(
            os.path.join(args.output_dir, "efficiency_agg.csv"),
            index=False,
        )
        latex_eff = df_to_latex_table(
            df_eff,
            cols=[
                "model_name",
                "num_points",
                "gflops",
                "mean_latency_ms",
                "throughput_pts_per_s",
            ],
            caption="Efficiency profile of different models and point resolutions.",
            label="tab:efficiency",
        )
        with open(
            os.path.join(args.output_dir, "table_efficiency.tex"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(latex_eff)

    df_search = aggregate_hyperparam_search(args.search_dir)
    if not df_search.empty:
        df_search.to_csv(
            os.path.join(args.output_dir, "hyperparam_search_agg.csv"),
            index=False,
        )
        latex_ablation = df_to_latex_table(
            df_search,
            cols=[
                "lr",
                "weight_decay",
                "label_smoothing",
                "test_oa",
                "test_macc",
            ],
            caption="Ablation over optimization hyper-parameters.",
            label="tab:ablation",
        )
        with open(
            os.path.join(args.output_dir, "table_ablation.tex"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(latex_ablation)

    df_rob = aggregate_robustness(args.robustness_csv)
    if not df_rob.empty:
        df_rob.to_csv(
            os.path.join(args.output_dir, "robustness_agg.csv"),
            index=False,
        )
        latex_rob = df_to_latex_table(
            df_rob,
            cols=["corruption", "severity", "oa", "macc"],
            caption="Robustness of a reference model under different corruptions.",
            label="tab:robustness",
        )
        with open(
            os.path.join(args.output_dir, "table_robustness.tex"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(latex_rob)


if __name__ == "__main__":
    main()
