# Performance Benchmarking and Optimization of Deep Learning-Based Point Cloud Processing Algorithms for Industrial Quality Inspection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

This repository provides the official implementation and experimental benchmark framework for the paper:

**Performance Benchmarking and Optimization of Deep Learning-Based Point Cloud Processing Algorithms for Industrial Quality Inspection**  
_Yuhan Li, Northeastern University_

The goal of this project is to establish a systematic, reproducible benchmarking framework for evaluating deep learning-based point cloud networks under industrial deployment constraints, spanning accuracy, computational efficiency, and robustness to sensor corruptions.

---

## 📋 Overview

Industrial quality inspection increasingly relies on 3D point cloud data from LiDAR and structured-light sensors. However, existing point cloud algorithms exhibit significant tradeoffs between:

-  **Recognition accuracy**
-  **Inference latency and memory footprint**
-  **Robustness under noise, occlusion, and density variation**

This repository implements a **multi-dimensional benchmark** that evaluates representative point cloud architectures across realistic industrial deployment scenarios, enabling data-driven algorithm selection and optimization.

---

## ✨ Key Contributions

-  ✅ **Unified benchmarking framework** for accuracy, efficiency, and robustness
-  🎯 **Scenario-aware evaluation** reflecting real industrial constraints
-  📊 **Comparative analysis** of five representative point cloud architectures
-  🔄 **Reproducible pipelines** for training, evaluation, efficiency profiling, and robustness testing
-  📈 **Aggregation utilities** for generating publication-ready tables and figures

---

## 🏗️ Architectures Evaluated

The benchmark covers five widely used point cloud network families:

| Model                 | Category               |
| --------------------- | ---------------------- |
| **PointNet**          | Point-based            |
| **PointNet++**        | Hierarchical           |
| **DGCNN**             | Graph-based            |
| **Point Transformer** | Attention-based        |
| **PointNeXt**         | Optimized hierarchical |

---

## 🎯 Benchmark Scenarios

The framework defines three deployment scenarios, reflecting real industrial use cases:

| Scenario            | Point Count | Latency Target | Deployment Context            |
| ------------------- | ----------- | -------------- | ----------------------------- |
| **High-Throughput** | 1024        | < 50 ms        | Assembly lines                |
| **High-Precision**  | 4096        | ≤ 200 ms       | Aerospace / safety-critical   |
| **Embedded**        | 2048        | ~100 ms        | Edge / memory-limited systems |

Each scenario applies scenario-specific augmentation, resolution, and evaluation protocols.

---

## 📁 Repository Structure

```
.
├── 📄 industrial_pointcloud_data_preprocessing.py
│   Dataset loading, normalization, FPS sampling, augmentation,
│   and scenario-aware dataloader construction
│
├── 🏛️ model_zoo_pointcloud_networks.py
│   Unified model zoo (PointNet, PointNet++, DGCNN, Point Transformer, PointNeXt)
│
├── 🚀 training_evaluation_benchmark_runner.py
│   End-to-end training and evaluation pipeline (OA, mAcc)
│
├── 🔧 hyperparameter_search_and_ablation_runner.py
│   Hyperparameter search and ablation study driver
│
├── ⚡ efficiency_profiling_for_pointcloud_networks.py
│   FLOPs, latency, memory, and throughput benchmarking
│
├── 🛡️ robustness_evaluation_under_sensor_corruptions.py
│   Robustness testing under noise, dropout, rotation, and occlusion
│
├── 📊 reliability_curve_and_calibration_analysis.py
│   Calibration analysis (ECE, MCE, reliability diagrams)
│
├── 📈 result_aggregation_and_latex_table_export.py
│   Aggregation of results and LaTeX table generation
│
└── 📂 docs/
    Paper figures and presentation slides
```

---

## 💾 Datasets

### Synthetic Dataset

**ModelNet40**

-  12,311 CAD models, 40 classes
-  Used for classification benchmarking
-  📦 **Benchmark data included:** `data/pointcloud_benchmark_synthetic_dataset.xlsx`

### Industrial Dataset

**Real Laser-Scanned Components**

-  5,600 real laser-scanned components
-  Annotated defect regions for segmentation
-  Includes noise, occlusions, and density variation typical of factory environments

> ⚠️ **Note:** Due to licensing and size constraints, the full industrial dataset is not included in this repository. A synthetic benchmark dataset is provided in the `data/` directory for reference and testing purposes.

---

## 📊 Experimental Metrics

### 🎯 Accuracy

-  Overall Accuracy (OA)
-  Mean Class Accuracy (mAcc)
-  Mean IoU (for segmentation)

### ⚡ Efficiency

-  FLOPs (theoretical complexity)
-  Inference latency (CUDA events)
-  GPU memory usage
-  Throughput (points / second)

### 🛡️ Robustness

-  Gaussian noise
-  Point dropout
-  Global rotation
-  Local spatial occlusion
-  Mean corruption error across severities

---

## 🚀 Running Experiments

### Training and Evaluation

```bash
python training_evaluation_benchmark_runner.py \
 --model pointnext \
 --dataset-type modelnet40 \
 --scenario high_precision
```

### Efficiency Profiling

```bash
python efficiency_profiling_for_pointcloud_networks.py \
 --model point_transformer
```

### Robustness Evaluation

```bash
python robustness_evaluation_under_sensor_corruptions.py \
 --model pointnext \
 --checkpoint path/to/checkpoint.pth
```

### Hyperparameter Search

```bash
python hyperparameter_search_and_ablation_runner.py \
 --model dgcnn \
 --dataset-type modelnet40
```

### Result Aggregation

```bash
python result_aggregation_and_latex_table_export.py
```

---

## 🔄 Reproducibility

-  ✅ Fixed random seeds
-  ✅ Explicit preprocessing and augmentation
-  ✅ Deterministic evaluation protocols
-  ✅ Scenario-aware configuration
-  ✅ Hardware-aware efficiency measurements

> 🖥️ All experiments were conducted on **RTX 3090 GPUs** with PyTorch and CUDA.

---

## ⚠️ Limitations

-  Industrial datasets are smaller than image benchmarks
-  Specialized accelerators (e.g., sparse point hardware) are not evaluated
-  ModelNet40 may overestimate performance compared to factory data

---

## 🔮 Future Work

-  Sparse convolution and point-voxel hybrids
-  Multi-modal fusion (RGB + point clouds)
-  Continual learning under process drift
-  Uncertainty-aware deployment and calibration

---

## 📝 Citation

If you use this benchmark or codebase, please cite:

```bibtex
@article{li2025pointcloudbenchmark,
  title={Performance Benchmarking and Optimization of Deep Learning-Based Point Cloud Processing Algorithms for Industrial Quality Inspection},
  author={Li, Yuhan},
  journal={},
  year={2025}
}
```

---

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contact

**Yuhan Li**  
Northeastern University

For questions or collaboration opportunities, please open an issue or reach out directly.

---

<p align="center">Made with ❤️ for the Point Cloud Research Community</p>

```

```
