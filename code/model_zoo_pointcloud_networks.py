"""
model_zoo_pointcloud_networks.py

Unified model zoo and configuration hub for benchmarking point cloud
neural networks in industrial quality inspection.

Architectures covered:
    - PointNet
    - PointNet++ (MSG-style hierarchy) [simplified]
    - DGCNN
    - Point Transformer (simplified backbone)
    - PointNeXt-style hierarchical network

The goal of this module is not to re-implement every detail of the
original papers, but to provide a *consistent* interface and reasonably
faithful approximations for comparative benchmarking under a uniform
training and evaluation pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Type

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------


class SharedMLP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bn: bool = True):
        super().__init__()
        layers = [nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm1d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, C, N)
        return self.net(x)


def knn(x, k):
    # x: (B, C, N)
    inner = -2 * torch.matmul(x.transpose(2, 1), x)  # (B, N, N)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)  # (B, 1, N)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (B, N, k)
    return idx


def get_graph_feature(x, k=20):
    # x: (B, C, N)
    batch_size, num_dims, num_points = x.size()
    idx = knn(x, k=k)  # (B, N, k)
    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
    x = x.transpose(2, 1).contiguous()  # (B, N, C)
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2)
    return feature  # (B, 2C, N, k)


# ---------------------------------------------------------------------------
# PointNet
# ---------------------------------------------------------------------------


class PointNetClassifier(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int = 1024):
        super().__init__()
        self.mlp1 = SharedMLP(3, 64)
        self.mlp2 = SharedMLP(64, 128)
        self.mlp3 = SharedMLP(128, feature_dim)
        self.fc1 = nn.Linear(feature_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.3)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, N, 3)
        x = x.transpose(2, 1)  # (B, 3, N)
        x = self.mlp1(x)
        x = self.mlp2(x)
        x = self.mlp3(x)
        x = torch.max(x, 2)[0]  # global max pool, (B, F)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        logits = self.fc3(x)
        return logits


# ---------------------------------------------------------------------------
# DGCNN
# ---------------------------------------------------------------------------


class DGCNNClassifier(nn.Module):
    def __init__(self, num_classes: int, k: int = 20):
        super().__init__()
        self.k = k
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
        )
        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, N, 3)
        x = x.transpose(2, 1)  # (B, 3, N)
        x = get_graph_feature(x, k=self.k)  # (B, 6, N, k)
        x1 = self.conv1(x).max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x2 = self.conv2(x).max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x3 = self.conv3(x).max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x4 = self.conv4(x).max(dim=-1, keepdim=False)[0]

        x_cat = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv5(x_cat)
        x = torch.max(x, 2)[0]  # global max
        x = F.relu(self.bn6(self.linear1(x)))
        x = self.dp1(x)
        x = F.relu(self.bn7(self.linear2(x)))
        x = self.dp2(x)
        logits = self.linear3(x)
        return logits


# ---------------------------------------------------------------------------
# Simple Point Transformer backbone (high-level approximation)
# ---------------------------------------------------------------------------


class PointTransformerBlock(nn.Module):
    def __init__(self, dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape
        # construct kNN in Euclidean space using coordinates approximated by first 3 dims
        coords = x[..., :3].contiguous()
        dist = torch.cdist(coords, coords)  # (B, N, N)
        knn_idx = dist.topk(k=self.k, largest=False)[1]  # (B, N, k)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        idx_expanded = knn_idx.unsqueeze(-1).expand(B, N, self.k, C)
        k_neighbors = torch.gather(k.unsqueeze(1).expand(B, N, N, C), 2, idx_expanded)
        v_neighbors = torch.gather(v.unsqueeze(1).expand(B, N, N, C), 2, idx_expanded)

        q = q.unsqueeze(2)  # (B, N, 1, C)
        attn_scores = (q * k_neighbors).sum(-1, keepdim=True) / math.sqrt(C)
        attn = torch.softmax(attn_scores, dim=2)  # (B, N, k, 1)
        out = (attn * v_neighbors).sum(dim=2)  # (B, N, C)

        x = x + out
        x = self.norm1(x)
        x = x + self.ffn(x)
        x = self.norm2(x)
        return x


class PointTransformerClassifier(nn.Module):
    def __init__(self, num_classes: int, dim: int = 128, depth: int = 4, k: int = 16):
        super().__init__()
        self.input_proj = nn.Linear(3, dim)
        self.blocks = nn.ModuleList(
            [PointTransformerBlock(dim=dim, k=k) for _ in range(depth)]
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * dim, num_classes),
        )

    def forward(self, x):
        # x: (B, N, 3)
        x = self.input_proj(x)  # (B, N, D)
        for blk in self.blocks:
            x = blk(x)
        x = x.transpose(1, 2)  # (B, D, N)
        x = self.pool(x).squeeze(-1)
        logits = self.fc(x)
        return logits


# ---------------------------------------------------------------------------
# PointNeXt-style hierarchical backbone (simplified)
# ---------------------------------------------------------------------------


class PointNeXtBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels),
            nn.ReLU(inplace=True),
        )
        self.shortcut = (
            nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        # x: (B, N, C)
        residual = self.shortcut(x)
        x = self.mlp(x)
        return x + residual


class PointNeXtClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        base_dim: int = 64,
        num_stages: int = 4,
    ):
        super().__init__()
        self.input_proj = nn.Linear(3, base_dim)
        dims = [base_dim * (2 ** i) for i in range(num_stages)]
        blocks = []
        for i, d in enumerate(dims):
            in_c = dims[i - 1] if i > 0 else base_dim
            blocks.append(PointNeXtBlock(in_channels=in_c, out_channels=d))
        self.blocks = nn.ModuleList(blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(dims[-1], dims[-1]),
            nn.ReLU(inplace=True),
            nn.Linear(dims[-1], num_classes),
        )

    def forward(self, x):
        # x: (B, N, 3)
        x = self.input_proj(x)
        for blk in self.blocks:
            x = blk(x)
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        logits = self.fc(x)
        return logits


# ---------------------------------------------------------------------------
# Factory and configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    name: str
    num_classes: int
    extra_kwargs: Dict


MODEL_REGISTRY: Dict[str, nn.Module] = {
    "pointnet": PointNetClassifier,
    "dgcnn": DGCNNClassifier,
    "point_transformer": PointTransformerClassifier,
    "pointnext": PointNeXtClassifier,
}


def build_model(model_name: str, num_classes: int, **kwargs) -> nn.Module:
    model_name = model_name.lower()
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name={model_name}")
    ctor = MODEL_REGISTRY[model_name]
    return ctor(num_classes=num_classes, **kwargs)
