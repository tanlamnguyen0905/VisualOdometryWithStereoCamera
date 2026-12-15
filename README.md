# Instance-Aware Semantic Robust Stereo Visual Odometry in Dynamic Environments

> **Author:** Nguyen Lam Tan · **Advisor:** TS. Nguyen Thanh Tuan

An **Instance-Aware Semantic Robust Stereo Visual Odometry (VO)** system (hereafter referred to as semantic-aware Stereo VO) for urban dynamic environments, evaluated on the full **KITTI Odometry Benchmark (`00–10`)**.

Classical Stereo VO assumes most observed landmarks are static; moving vehicles and pedestrians create **clustered, systematic outliers** that bias RANSAC and robust M-estimators. Conversely, blind semantic masking (`DS-SLAM` / `DynaSLAM` style) discards valid static landmarks—especially **parked cars**—degrading inlier count and Hessian conditioning. This system combines pretrained real-time instance segmentation (**YOLOv8s-Seg**, providing both semantic class `labels` and per-object `instance_ids` for potentially dynamic classes) with instance-level geometric verification, adaptive weighting, and per-object motion compensation.

---

## Core Contributions & Features

1. **Threshold-Free $\chi^2_2$ Temporal Motion Verification (`semantic/temporal_filter.py`):** Separates *moving* vs. *parked* instances over 2/3-frame windows (`t-2..t`) without a manual pixel threshold by combining Stage-1 static-anchor (`~M`) covariance $\hat{\Sigma}_{\text{static}}$, analytical stereo-ray disparity uncertainty $\Delta\Sigma_{\text{ray}, i}$, asymmetric core/halo mask morphology (`erode` to vote, `dilate` to sweep), 2-D rigid directional coherence $\kappa_j$, and inter-frame Bayesian Log-Odds memory.
2. **Adaptive Soft-Weighting in Motion-Only BA (`semantic_vo/soft_weighting.py`):** Replaces binary `0/1` feature deletion with a continuous diagonal confidence weight matrix `W` in 2-view Motion-Only (Pose-Only) Hybrid BA (`Σ w_i · ρ_Huber(‖e_i‖²)`).
3. **Decoupled Dual-Gate 6-DoF Motion Compensation (`semantic_vo/motion_compensation.py`):** Estimates rigid-body object motion `T_obj ∈ SE(3)` via core-preferential Kabsch/ICP strictly on high-confidence rigid vehicle clusters (`car`, `truck`, `bus`, $Z_{\text{med}} \le 28\text{ m}$) and warps dynamic 3D points into pseudo-static BA constraints.
4. **Semantic Saliency Sampling (`stereo_vo/saliency.py`):** Computes spatial density `ρ(x,y) = α(1 - P_dyn) + β‖∇I‖` with grid-stratified NMS for uniform static keypoint coverage and improved Hessian conditioning.
5. **Object-Size Depth Prior (`semantic_vo/depth_prior.py`):** Regularizes stereo depth `Z = f·B / d` with semantic bounding-box width priors (`λ‖Depth - D_sem‖²`).
6. **Real-Time VO Backend & Interactive Tooling:** Analytic-Jacobian Motion-Only Hybrid BA, exact wall-clock RANSAC/BA telemetry, async I/O prefetch, offline mask caching (`data/masks/`), and an interactive **Streamlit Dashboard** (`app.py`).

---

## KITTI Odometry (`00–10`) Benchmark Results

All 5 methods were evaluated under identical non-semantic settings (`ORB`, `nfeatures=2000`, Grid-Stratified NMS, `BFMatcher`, `solvePnPRansac`, Motion-Only Huber BA, `SE(3)`-aligned ATE, unaligned KITTI RPE, fixed seed `42`). Full unified results are in [`result_new.csv`](./result_new.csv), fixed-threshold (`2.5 px`) baseline results in [`result.csv`](./result.csv), and side-by-side statistical comparisons in [`kitti_00_10_comparison.ipynb`](./kitti_00_10_comparison.ipynb).

### Mean across 10 Urban / Suburban Sequences (`00, 02–10`, excluding highway `01`)

| Method | Config | ATE RMSE (m) ↓ | RPE `t_err` (%) ↓ | RPE `r_err` (°/100m) ↓ | Scale Drift ↓ | Mean Inliers ↑ | VO Backend FPS* ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **M1** Baseline | `configs/baseline.yaml` | 10.48 | 1.874 | 0.962 | 0.0065 | 125.2 | **23.5** |
| **M2-mask** Blind Mask | `configs/mask_only.yaml` | 10.76 | 1.904 | 0.971 | 0.0068 | 121.6 | 20.6 |
| **M2** Unified Temporal Hard | `configs/hard_temporal.yaml` | 10.83 *(11-seq: **23.75**)* | 1.918 *(11-seq: **3.349**)* | 0.963 | 0.0065 | 125.7 | 19.0 |
| **M2b** Unified Soft-Weighting | `configs/soft_weight.yaml` | 10.52 | 1.892 | 0.955 | 0.0065 | 126.9 | 18.2 |
| **M3** Unified Full Hybrid | `configs/motion_comp.yaml` | **9.51** | **1.824** | **0.948** | **0.0055** | **127.0** | 18.0 |

### Selected Dynamic Sequences (`ATE RMSE [m]` ↓ / `RPE t_err [%]` ↓)

| Seq | Frames | **M1** Baseline | **M2-mask** Blind | **M2** Unified Hard | **M2b** Unified Soft-W | **M3** Unified Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| **00** | 4541 | 24.68 / 2.580% | 28.58 / 2.668% | 26.16 / 2.552% | 26.08 / 2.499% | **23.55 / 2.409%** |
| **02** | 4661 | 35.86 / 2.113% | 35.95 / 2.115% | 36.51 / 2.105% | 34.64 / 2.068% | **29.99 / 2.003%** |
| **04** | 271 | 1.09 / 1.047% | 0.98 / 1.000% | 1.21 / 1.162% | 0.94 / **0.973%** | **0.73 / 0.814%** |
| **05** | 2761 | 8.66 / 1.667% | 7.91 / 1.652% | 7.93 / 1.671% | 7.90 / 1.631% | **6.68 / 1.575%** |
| **06** | 1101 | **4.40 / 1.824%** | 4.45 / 1.860% | 5.55 / 2.011% | 5.41 / 1.936% | 4.51 / 1.856% |
| **07** | 1101 | 4.83 / 2.252% | **4.27 / 1.979%** | 4.31 / 1.981% | 5.17 / 2.301% | 5.36 / 2.184% |
| **09** | 1591 | 9.45 / 2.425% | 10.23 / 2.363% | 10.68 / 2.387% | 10.01 / 2.368% | **8.49 / 2.221%** |

> **\*Runtime & Scope Notes:**
> - **VO Backend FPS vs. Live Segmentation:** Reported `VO Backend FPS` (`18.0–23.5 FPS`) measures the complete Python stereo VO + temporal $\chi^2_2$ + ICP/BA backend using precomputed/cached `.npz` YOLOv8s-Seg masks (`t_seg ≈ 0.1 ms`), isolating algorithmic VO overhead under identical hot-cache CPU conditions. Running `yolov8s-seg.pt` live inline adds `~6–12 ms/frame` on a discrete CUDA GPU (FP16) or `~60–110 ms/frame` on CPU-only hardware.
> - **Frame-to-Frame VO vs. Multi-Keyframe SLAM:** This repository implements a pure **2-view frame-to-frame Stereo VO** pipeline (Motion-Only Hybrid BA without sliding-window local map BA or loop closure). Its `1.82%` urban translational drift outperforms classic frame-to-frame C++ stereo odometry (`VISO2-S ≈ 2.44% t_err` on KITTI), while full C++ multi-keyframe SLAM systems (`ORB-SLAM2` / `DynaSLAM` with local map BA) achieve `~0.7–1.1% t_err`.
> - **Highway sequence `01`:** High speed and sparse texture reduce stereo correspondences to `~35 inliers/frame` across all methods (`M2: 152.9 m`, `M2-mask: 156.8 m`, `M3: 173.7 m`, `M1: 192.2 m`); across all 11 sequences (`00–10`), `M2` achieves the lowest overall mean ATE (`23.75 m`) and lowest `t_err` (`3.349%`).

---

## Repository Structure

```text
VisualOdometryWithStereoCamera/
├── configs/                    # YAML configs for M1, M2-mask, M2, M2b, M3
├── docs/                       # System architecture & theoretical notes
├── evaluation/                 # ATE (SE3/Sim3), KITTI RPE, diagnostics, 2D/3D plots
├── scripts/                    # Batch KITTI 00–10 runner, baseline runners, Pareto plots, ablations
├── semantic/                   # YOLOv8s-Seg wrapper, LUT dynamic mask, 3-frame temporal filter
├── semantic_vo/                # Hard filter, soft weighting (W), 6-DoF ICP motion comp, depth prior
├── stereo_vo/                  # Dataset loader, ORB/saliency NMS, matching, triangulation, PnP/Hybrid BA, pipeline
├── tests/                      # Unit & integration test suite (pytest)
├── app.py                        # Interactive Streamlit dashboard
├── main.py                       # Canonical CLI entry point
├── kitti_00_10_comparison.ipynb  # Unified Chi²-2 (result_new.csv) vs Fixed 2.5px (result.csv) notebook
├── kitti_00_10_analysis.ipynb    # Original KITTI 00–10 baseline analysis notebook
├── result_new.csv                # Unified threshold-free KITTI 00–10 benchmark results (55 rows)
├── result.csv                    # Fixed-threshold (2.5 px) KITTI 00–10 baseline results (55 rows)
└── requirements.txt              # Python dependencies
```

---

## Quick Start

### 1. Environment Setup (with `uv`)

```powershell
uv sync
```

> Uses Python `3.12` (`.python-version`) and locked dependencies in `uv.lock`, including PyTorch CUDA 11.8 (`cu118`) from `pyproject.toml`.
> Legacy `pip install -r requirements.txt` is still kept for reference.

Place KITTI Odometry stereo sequences under `data/sequences/<seq>/` (`image_0/`, `image_1/`, `calib.txt`, `times.txt`) and ground-truth poses at `data/sequences/<seq>.txt` (`00.txt..10.txt`).

### 2. Launch Interactive Streamlit Demo

```powershell
uv run streamlit run app.py
```

### 3. Run Single Sequence via CLI

```powershell
# M1: Geometric-only baseline
uv run python main.py --config configs/baseline.yaml --seq data/sequences/09 --out experiments/m1_09

# M2-mask: Blind mask-only replay (DS-SLAM / DynaSLAM style)
uv run python main.py --config configs/mask_only.yaml --seq data/sequences/09 --out experiments/m2_mask_09

# M2: Selective 3-frame temporal hard filter (retains parked cars)
uv run python main.py --config configs/hard_temporal.yaml --seq data/sequences/09 --out experiments/m2_09

# M2b: Adaptive soft-weighting in BA
uv run python main.py --config configs/soft_weight.yaml --seq data/sequences/09 --out experiments/m2b_09

# M3: Full Hybrid BA (soft weighting + 6-DoF ICP motion comp + saliency + depth prior)
uv run python main.py --config configs/motion_comp.yaml --seq data/sequences/09 --out experiments/m3_09
```

Useful optional flags: `--frames 0:500`, `--offline-masks data/masks/09`, `--no-compensation`, `--seed 42`, `--dry-run`.

### 4. Precompute Offline Masks & Run Full KITTI `00–10` Benchmark

```powershell
# Precompute YOLOv8s-Seg masks for a sequence (optional, for fast CPU/repeat runs)
python -m semantic.segmentation --seq data/sequences/09 --offline

# Run all 5 methods across KITTI 00–10 (resumable, updates result.csv)
python scripts/run_kitti_00_10.py
```

### 5. Evaluate & Plot

```powershell
python -m evaluation.ate --gt data/sequences/09.txt --pred experiments/m3_09/poses_pred.txt --align se3
python -m evaluation.rpe --gt data/sequences/09.txt --pred experiments/m3_09/poses_pred.txt --delta 100
python -m evaluation.diagnostics --gt data/sequences/09.txt --pred experiments/m3_09/poses_pred.txt --per-frame experiments/m3_09/per_frame.csv
python -m evaluation.trajectory_visualization --gt data/sequences/09.txt --pred experiments/m3_09/poses_pred.txt --out experiments/m3_09/trajectory.png
python scripts/plot_pareto.py --runs experiments/*/metrics.json --out experiments/tradeoff.png
```

### 6. Run Tests

```powershell
pytest
```

---

## Documentation (`docs/`)

| Document | Description |
|---|---|
| [`docs/PROJECT_DEFINITION.md`](./docs/PROJECT_DEFINITION.md) | System architecture, 5 core mechanisms, Hybrid BA objective, module map, config/CLI contracts, and KITTI `00–10` benchmark summary. |
| [`docs/THEORY_NOTE.md`](./docs/THEORY_NOTE.md) | Mathematical foundations: pinhole & stereo geometry, epipolar geometry, PnP, RANSAC, Levenberg–Marquardt BA, and why clustered dynamic outliers break standard robust losses. |
