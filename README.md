# Semantic-Aware Robust Stereo Visual Odometry in Dynamic Environments

> **Author:** Nguyen Lam Tan · **Advisor:** TS. Nguyen Thanh Tuan  
> **Version:** 0.2.0 (Selective Motion Compensation + Adaptive Weighting)

## Overview

Classical Stereo Visual Odometry (VO) assumes most observed landmarks belong to a static scene. In urban traffic, moving vehicles and pedestrians create **clustered, systematic outliers** that bias standard RANSAC and robust M-estimators (Huber / Tukey), causing trajectory drift (`t_err`, `r_err`). Conversely, naive hard-masking (`DS-SLAM` / `DynaSLAM` style) discards 40–50% of features in dense urban scenes, including **parked cars** that are valid static constraints.

This repository implements a **Semantic-Aware Robust Stereo VO** system that combines pretrained real-time semantic segmentation (**YOLOv8-Seg / Fast-SCNN**) with geometric verification across five core directions:

1. **Temporal Consistency Check (`FR-14`, `FR-15`):** Separates *parked* vs. *moving* instances using 3-frame geometric reprojection residuals (`t-2..t`), retaining 100% of static parked-car features.
2. **Adaptive Soft-Weighting in BA (`FR-16`):** Replaces binary `0/1` deletion with a diagonal confidence weight matrix `W` in Bundle Adjustment (`Σ w_i ‖e_i‖²`).
3. **Per-Object 6-DoF Motion Compensation (`FR-17`, breakthrough):** Estimates rigid-body object motion `T_obj ∈ SE(3)` via ICP on dynamic 3D clusters and warps them into pseudo-static BA constraints.
4. **Semantic Saliency Sampling (`FR-5`):** Enforces uniform keypoint coverage on static classes (`Road`, `Building`, `Pole`) via density map `ρ(x,y) = α(1 - P_dyn) + β‖∇I‖` to improve Hessian conditioning.
5. **Object-Size Depth Prior (`FR-18`):** Regularises stereo depth `Z = fB/d` using semantic bounding-box width priors (`λ‖Depth - D_sem‖²`) to mitigate scale drift.

---

## Documentation Map (`docs/`)

All project specifications, theoretical derivations, evaluation protocols, and task checklists are consolidated into 3 non-overlapping documents in [`docs/`](./docs/):

| Document | Purpose |
|---|---|
| [`docs/PROJECT_DEFINITION.md`](./docs/PROJECT_DEFINITION.md) | **Master Specification & Evaluation Plan:** System architecture (`§4`), v0.1.0→v0.2.0 evolution (`§1.3`), objectives (`O1–O10`) & research questions (`RQ1–RQ7`), functional/non-functional/interface requirements (`FR-1..FR-31`, `NFR-1..7`, `DR-1..7`, `IR-1..6`, `§5`), experimental protocol (`M1–M3`), metrics (`ATE, RPE, inlier_gain, hessian_cond`), ablations (`A1–A8`), and acceptance gates (`G1–G5`, `§6`). |
| [`docs/THEORY_NOTE.md`](./docs/THEORY_NOTE.md) | **Theoretical Foundations:** Pinhole & stereo geometry, epipolar geometry, PnP, RANSAC, Levenberg–Marquardt BA, and mathematical proof of why clustered dynamic outliers break standard robust losses. |
| [`docs/TASK.md`](./docs/TASK.md) | **Roadmap & Execution Checklist:** 16-week timeline (`§1`), phase-by-phase implementation tasks (`§2`), experiment/gate verification checklist (`§3`), Git workflow conventions, and quick-start CLI commands (`§4`). |

---

## Repository Structure

```text
VisualOdometryWithStereoCamera/
├── configs/                        # YAML experiment configs (FR-28..FR-29)
├── data/sequences/                 # KITTI Odometry stereo sequences (00..21) & GT poses (00.txt..10.txt)
├── docs/                           # Project documentation (v0.2.0)
├── evaluation/                     # ATE, RPE, Hessian/inlier diagnostics, trajectory visualization
├── experiments/                    # Logged runs: poses_pred.txt, metrics.json, per_frame.csv, plots
├── semantic/                       # Real-time segmentation (YOLOv8-Seg/Fast-SCNN), dynamic mask, temporal check
├── semantic_vo/                    # Selective hard filter, soft weighting (W), ICP motion compensation, depth prior
├── stereo_vo/                      # Feature extraction, saliency sampler, stereo/temporal matching, PnP/BA
├── main.py                         # Canonical CLI entry point (IR-1)
└── requirements.txt                # Pinned Python dependencies
```

---

## Quick Start

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Validate Setup & Dataset (`Task 0` Dry-Run)

```powershell
python main.py --config configs/baseline.yaml --seq data/sequences/09 --dry-run
```

### 3. Run Experiments (Methods Under Test `M1–M3`)

```powershell
# M1: Geometric-only baseline
python main.py --config configs/baseline.yaml --seq data/sequences/09 --out experiments/baseline

# M2: Selective temporal-aware hard filter (keeps parked cars)
python main.py --config configs/hard_temporal.yaml --seq data/sequences/09 --out experiments/hard_temporal

# M2-mask: Blind mask-only replay (DS-SLAM / DynaSLAM style)
python main.py --config configs/mask_only.yaml --seq data/sequences/09 --out experiments/mask_only

# M2b: Adaptive soft-weighting in BA
python main.py --config configs/soft_weight.yaml --seq data/sequences/09 --out experiments/soft

# M3: Full hybrid BA (soft weighting + ICP motion compensation + saliency + depth prior)
python main.py --config configs/motion_comp.yaml --seq data/sequences/09 --out experiments/motion_09
```

### 4. Evaluate Trajectory & Diagnostics

```powershell
python -m evaluation.ate --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --align se3
python -m evaluation.rpe --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --delta 100
python -m evaluation.diagnostics --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --per-frame experiments/motion_09/per_frame.csv
```
