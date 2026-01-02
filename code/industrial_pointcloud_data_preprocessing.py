"""
industrial_pointcloud_data_preprocessing.py

End-to-end data preprocessing and augmentation pipeline for the
benchmark "Performance Benchmarking and Optimization of Deep
Learning-Based Point Cloud Processing Algorithms for Industrial
Quality Inspection".

This module provides:
    - Unified Dataset abstraction for ModelNet40 and industrial scans
    - Point sampling (1024 / 2048 / 4096) and normalization to unit sphere
    - On-the-fly augmentation (rotation, jitter, dropout, occlusion masks)
    - Scenario-aware dataset configuration (high-throughput, high-precision,
      embedded) consistent with the benchmark design
    - Reproducible train/val/test splits

The code is written in a research-oriented style, with an emphasis on
clarity and explicit control over preprocessing choices rather than
hidden magic.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def normalize_to_unit_sphere(points: np.ndarray) -> np.ndarray:
    """
    Normalize point cloud to zero-mean and unit sphere.

    Args:
        points: (N, 3) xyz array

    Returns:
        normalized (N, 3) array
    """
    assert points.ndim == 2 and points.shape[1] == 3, "Expect (N, 3) points"
    centroid = points.mean(axis=0, keepdims=True)
    centered = points - centroid
    max_radius = np.linalg.norm(centered, axis=1).max() + 1e-8
    return centered / max_radius


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Farthest Point Sampling (FPS) for downsampling dense point clouds.

    This is a simple NumPy implementation suitable for research-scale
    experiments. For large-scale production, consider optimized CUDA
    kernels from existing point cloud libraries.

    Args:
        points: (N, 3)
        n_samples: number of points to sample

    Returns:
        (n_samples, 3) sampled points
    """
    N = points.shape[0]
    if N <= n_samples:
        return points

    sampled_idx = np.zeros(n_samples, dtype=np.int64)
    distances = np.full(N, 1e10, dtype=np.float32)

    # Initialize with a random point
    farthest = np.random.randint(0, N)
    for i in range(n_samples):
        sampled_idx[i] = farthest
        centroid = points[farthest, :][None, :]
        dist = np.sum((points - centroid) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = np.argmax(distances)

    return points[sampled_idx, :]


def random_rotation_z(points: np.ndarray) -> np.ndarray:
    """
    Random rotation around Z-axis.
    """
    theta = np.random.uniform(0, 2 * math.pi)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    R = np.array([[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]])
    return points @ R.T


def random_jitter(points: np.ndarray, sigma: float = 0.01, clip: float = 0.05):
    noise = np.clip(np.random.normal(0.0, sigma, size=points.shape), -clip, clip)
    return points + noise


def random_point_dropout(points: np.ndarray, max_dropout_ratio: float = 0.2):
    """
    Randomly drop a fraction of points (set to first point) to simulate
    incomplete scans.
    """
    dropout_ratio = np.random.uniform(0.0, max_dropout_ratio)
    N = points.shape[0]
    drop_idx = np.random.rand(N) < dropout_ratio
    if not drop_idx.any():
        return points
    points[drop_idx] = points[0]  # simple placeholder
    return points


def random_occlusion_sphere(points: np.ndarray, max_radius_ratio: float = 0.25):
    """
    Apply a contiguous occlusion by zeroing points inside a random sphere.
    """
    N = points.shape[0]
    if N == 0:
        return points
    radius = np.random.uniform(0.05, max_radius_ratio)
    center_idx = np.random.randint(0, N)
    center = points[center_idx]
    distances = np.linalg.norm(points - center, axis=1)
    mask = distances <= radius
    if not mask.any():
        return points
    points[mask] = points[0]
    return points


# ---------------------------------------------------------------------------
# Scenario config
# ---------------------------------------------------------------------------


@dataclass
class ScenarioConfig:
    """
    Configuration for a deployment scenario, as defined in the benchmark.

    High-throughput:
        - 1024 points
        - strict latency, lighter augmentation
    High-precision:
        - 4096 points
        - stronger augmentation, tolerate heavier compute
    Embedded:
        - 2048 points
        - moderate augmentation, memory-aware
    """

    name: str
    num_points: int
    max_dropout_ratio: float
    noise_sigma: float
    occlusion_radius_ratio: float


SCENARIO_PRESETS: Dict[str, ScenarioConfig] = {
    "high_throughput": ScenarioConfig(
        name="high_throughput",
        num_points=1024,
        max_dropout_ratio=0.1,
        noise_sigma=0.01,
        occlusion_radius_ratio=0.15,
    ),
    "high_precision": ScenarioConfig(
        name="high_precision",
        num_points=4096,
        max_dropout_ratio=0.2,
        noise_sigma=0.02,
        occlusion_radius_ratio=0.25,
    ),
    "embedded": ScenarioConfig(
        name="embedded",
        num_points=2048,
        max_dropout_ratio=0.15,
        noise_sigma=0.015,
        occlusion_radius_ratio=0.2,
    ),
}


# ---------------------------------------------------------------------------
# Dataset implementations
# ---------------------------------------------------------------------------


@dataclass
class PointCloudRecord:
    path: str
    label: int
    meta: Dict[str, str]


class BasePointCloudDataset(Dataset):
    """
    Abstract base dataset implementing common augmentation logic.

    Concrete subclasses should implement `_load_raw_point_cloud` and
    `_get_records` to support different data sources.
    """

    def __init__(
        self,
        split: str,
        scenario: ScenarioConfig,
        augment: bool = True,
        cache_in_memory: bool = False,
    ) -> None:
        assert split in {"train", "val", "test"}
        self.split = split
        self.scenario = scenario
        self.augment = augment
        self.cache_in_memory = cache_in_memory

        self.records: List[PointCloudRecord] = self._get_records(split)
        self.cache: Dict[int, np.ndarray] = {}

    # ----- abstract methods -------------------------------------------------

    def _get_records(self, split: str) -> List[PointCloudRecord]:  # pragma: no cover
        raise NotImplementedError

    def _load_raw_point_cloud(self, path: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    # ----- core dataset API -------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]

        if self.cache_in_memory and idx in self.cache:
            points = self.cache[idx].copy()
        else:
            points = self._load_raw_point_cloud(rec.path)
            points = normalize_to_unit_sphere(points)
            points = farthest_point_sampling(points, self.scenario.num_points)
            if self.cache_in_memory:
                self.cache[idx] = points.copy()

        if self.augment and self.split == "train":
            points = random_rotation_z(points)
            points = random_jitter(points, sigma=self.scenario.noise_sigma)
            points = random_point_dropout(
                points, max_dropout_ratio=self.scenario.max_dropout_ratio
            )
            points = random_occlusion_sphere(
                points, max_radius_ratio=self.scenario.occlusion_radius_ratio
            )

        points = torch.from_numpy(points.astype(np.float32))  # (N, 3)
        label = torch.tensor(rec.label, dtype=torch.long)
        return points, label


class ModelNet40Dataset(BasePointCloudDataset):
    """
    ModelNet40 dataset wrapper.

    Assumes preprocessed .npy files with shape (N, 3) stored in
    `root/points/{split}/{class_name}/{model_id}.npy` and a mapping file
    listing (path, label).
    """

    def __init__(
        self,
        root: str,
        split: str,
        scenario: ScenarioConfig,
        mapping_csv: str,
        augment: bool = True,
        cache_in_memory: bool = False,
    ) -> None:
        self.root = root
        self.mapping_csv = mapping_csv
        super().__init__(split=split, scenario=scenario, augment=augment, cache_in_memory=cache_in_memory)

    def _get_records(self, split: str) -> List[PointCloudRecord]:
        import csv

        records: List[PointCloudRecord] = []
        with open(self.mapping_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] != split:
                    continue
                path = os.path.join(self.root, row["rel_path"])
                label = int(row["label"])
                meta = {"class_name": row.get("class_name", ""), "model_id": row.get("model_id", "")}
                records.append(PointCloudRecord(path=path, label=label, meta=meta))
        return records

    def _load_raw_point_cloud(self, path: str) -> np.ndarray:
        arr = np.load(path)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            return arr[:, :3]
        raise ValueError(f"Unexpected point shape in {path}: {arr.shape}")


class IndustrialScanDataset(BasePointCloudDataset):
    """
    Industrial point cloud dataset wrapper.

    Assumes each scan is stored as an .npy or .npz file with coordinates
    (and optionally per-point labels for segmentation tasks). For
    classification tasks we only use the global class label.
    """

    def __init__(
        self,
        root: str,
        split: str,
        scenario: ScenarioConfig,
        index_csv: str,
        use_segmentation_labels: bool = False,
        augment: bool = True,
        cache_in_memory: bool = False,
    ) -> None:
        self.root = root
        self.index_csv = index_csv
        self.use_segmentation_labels = use_segmentation_labels
        super().__init__(split=split, scenario=scenario, augment=augment, cache_in_memory=cache_in_memory)

    def _get_records(self, split: str) -> List[PointCloudRecord]:
        import csv

        records: List[PointCloudRecord] = []
        with open(self.index_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] != split:
                    continue
                path = os.path.join(self.root, row["rel_path"])
                label = int(row["label"])
                meta = {
                    "scan_id": row.get("scan_id", ""),
                    "part_family": row.get("part_family", ""),
                    "defect_type": row.get("defect_type", ""),
                }
                records.append(PointCloudRecord(path=path, label=label, meta=meta))
        return records

    def _load_raw_point_cloud(self, path: str) -> np.ndarray:
        if path.endswith(".npz"):
            data = np.load(path)
            points = data["points"]
        else:
            points = np.load(path)
        if points.ndim == 2 and points.shape[1] >= 3:
            return points[:, :3]
        raise ValueError(f"Unexpected point shape in {path}: {points.shape}")


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------


@dataclass
class DataLoaderConfig:
    batch_size: int = 32
    num_workers: int = 4
    drop_last: bool = True
    pin_memory: bool = True


def build_dataloaders_for_scenario(
    scenario_name: str,
    dataset_type: str,
    root: str,
    mapping_or_index_csv: str,
    loader_cfg: Optional[DataLoaderConfig] = None,
    use_segmentation_labels: bool = False,
) -> Dict[str, DataLoader]:
    """
    Build train/val/test dataloaders for a given scenario and dataset.

    Args:
        scenario_name: "high_throughput" / "high_precision" / "embedded"
        dataset_type: "modelnet40" / "industrial"
    """
    scenario = SCENARIO_PRESETS[scenario_name]
    loader_cfg = loader_cfg or DataLoaderConfig()

    if dataset_type == "modelnet40":
        dataset_cls = ModelNet40Dataset
        ds_kwargs = {"root": root, "mapping_csv": mapping_or_index_csv}
    elif dataset_type == "industrial":
        dataset_cls = IndustrialScanDataset
        ds_kwargs = {
            "root": root,
            "index_csv": mapping_or_index_csv,
            "use_segmentation_labels": use_segmentation_labels,
        }
    else:
        raise ValueError(f"Unknown dataset_type={dataset_type}")

    loaders: Dict[str, DataLoader] = {}
    for split in ["train", "val", "test"]:
        ds = dataset_cls(
            split=split,
            scenario=scenario,
            augment=(split == "train"),
            cache_in_memory=(split == "train"),
            **ds_kwargs,
        )
        shuffle = split == "train"
        loaders[split] = DataLoader(
            ds,
            batch_size=loader_cfg.batch_size,
            shuffle=shuffle,
            num_workers=loader_cfg.num_workers,
            drop_last=loader_cfg.drop_last if split == "train" else False,
            pin_memory=loader_cfg.pin_memory,
        )
    return loaders
