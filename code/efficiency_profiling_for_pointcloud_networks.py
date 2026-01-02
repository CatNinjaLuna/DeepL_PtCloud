"""
efficiency_profiling_for_pointcloud_networks.py

Computational efficiency benchmarking script for point cloud networks.

This module focuses on the *efficiency* dimension of the benchmark:
    - FLOPs estimation (per forward pass)
    - Latency measurement using CUDA events
    - Peak GPU memory consumption
    - Throughput in points/second

It is intended to approximate the protocol described in the manuscript,
using PyTorch utilities and a small synthetic batch of point clouds
with varying resolutions (1024 / 2048 / 4096).

Note: The exact numerical results will depend on hardware and the
choice of FLOPs profiler; here we integrate with fvcore if available,
and otherwise fall back to a simple parameter-count based proxy.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np
import torch

from model_zoo_pointcloud_networks import build_model


try:
    from fvcore.nn import FlopCountAnalysis

    HAS_FVCORE = True
except ImportError:  # pragma: no cover
    HAS_FVCORE = False


@dataclass
class EfficiencyConfig:
    model_name: str
    num_classes: int = 40
    batch_size: int = 32
    device: str = "cuda"
    n_warmup_iters: int = 10
    n_timing_iters: int = 50
    output_dir: str = "efficiency_benchmarks"


def _generate_dummy_points(batch_size: int, num_points: int) -> torch.Tensor:
    # points sampled from unit cube, then normalized to unit sphere
    pts = torch.rand(batch_size, num_points, 3) - 0.5
    radius = torch.norm(pts, dim=-1, keepdim=True).max(dim=1, keepdim=True)[0] + 1e-8
    pts = pts / radius
    return pts


def measure_latency_and_memory(
    model: torch.nn.Module,
    cfg: EfficiencyConfig,
    num_points: int,
) -> Dict[str, float]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    x = _generate_dummy_points(cfg.batch_size, num_points).to(device)
    labels = torch.zeros(cfg.batch_size, dtype=torch.long, device=device)

    # Warmup
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(cfg.n_warmup_iters):
        with torch.no_grad():
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Timing
    if device.type == "cuda":
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
    times: List[float] = []

    for _ in range(cfg.n_timing_iters):
        if device.type == "cuda":
            starter.record()
        t0 = time.time()
        with torch.no_grad():
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, labels)
        if device.type == "cuda":
            ender.record()
            torch.cuda.synchronize()
            elapsed_ms = starter.elapsed_time(ender)
        else:
            elapsed_ms = (time.time() - t0) * 1000.0
        times.append(elapsed_ms)

    mean_latency_ms = float(np.mean(times))
    std_latency_ms = float(np.std(times))

    if device.type == "cuda":
        peak_mem_bytes = torch.cuda.max_memory_allocated(device)
        peak_mem_gb = peak_mem_bytes / (1024 ** 3)
    else:
        peak_mem_gb = 0.0

    throughput_pts_per_s = (
        cfg.batch_size * num_points / (mean_latency_ms / 1000.0)
    )

    return {
        "mean_latency_ms": mean_latency_ms,
        "std_latency_ms": std_latency_ms,
        "peak_mem_gb": peak_mem_gb,
        "throughput_pts_per_s": float(throughput_pts_per_s),
    }


def estimate_flops(
    model: torch.nn.Module,
    cfg: EfficiencyConfig,
    num_points: int,
) -> float:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    x = _generate_dummy_points(1, num_points).to(device)

    if HAS_FVCORE:
        flops_ana = FlopCountAnalysis(model, x)
        flops = flops_ana.total()
        return float(flops / 1e9)  # GFLOPs

    # Fallback: rough proxy based on parameter count
    n_params = sum(p.numel() for p in model.parameters())
    # Assume each parameter incurs a constant factor ops per point
    flops_per_point = 10.0
    flops = n_params * flops_per_point * num_points
    return float(flops / 1e9)


def run_efficiency_benchmark(cfg: EfficiencyConfig) -> List[Dict[str, float]]:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model_name, num_classes=cfg.num_classes).to(device)

    resolutions = [1024, 2048, 4096]
    results: List[Dict[str, float]] = []

    for n_pts in resolutions:
        print(f"[Efficiency] Model={cfg.model_name} points={n_pts}")
        stats_time = measure_latency_and_memory(model, cfg, num_points=n_pts)
        gf = estimate_flops(model, cfg, num_points=n_pts)
        row = {
            "model_name": cfg.model_name,
            "num_points": n_pts,
            "batch_size": cfg.batch_size,
            "gflops": gf,
            **stats_time,
        }
        results.append(row)

    out_path = os.path.join(
        cfg.output_dir,
        f"efficiency_{cfg.model_name}.json",
    )
    import json

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), "results": results}, f, indent=2)

    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Efficiency benchmarking for point cloud networks."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--num-classes", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=str, default="efficiency_benchmarks")
    args = parser.parse_args()

    cfg = EfficiencyConfig(
        model_name=args.model,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    run_efficiency_benchmark(cfg)


if __name__ == "__main__":
    main()
