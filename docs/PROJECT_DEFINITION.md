# System Architecture, Specification & Evaluation Reference

> **Project:** Instance-Aware Semantic Robust Stereo Visual Odometry in Dynamic Environments  
> **Author:** Nguyen Lam Tan · **Advisor:** TS. Nguyen Thanh Tuan  
> **Companion doc:** [`THEORY_NOTE.md`](./THEORY_NOTE.md) (stereo geometry, PnP, RANSAC, BA, and limits of robust losses)

---

## 1. Problem Statement & Core Approach

Classical Stereo Visual Odometry (VO) estimates camera ego-motion (`T ∈ SE(3)`) from consecutive rectified stereo frames (`Z = f·B / d`) under the assumption that most observed landmarks belong to a static scene. In urban traffic, moving vehicles and pedestrians create **clustered, systematic outliers** that are internally rigid and geometrically self-consistent, biasing standard RANSAC and robust M-estimators (Huber / Tukey) and causing trajectory drift (`t_err`, `r_err`).

Conversely, **blind hard-masking** (such as `DS-SLAM` / `DynaSLAM` deleting every `Car` / `Person` pixel) discards valid static landmarks—especially **parked cars**—weakening spatial feature distribution and degrading Hessian conditioning (`cond(H)`).

This system implements an **Instance-Aware Semantic Robust Stereo VO** pipeline (hereafter referred to as semantic-aware Stereo VO) powered by real-time instance segmentation (**YOLOv8s-Seg**, emitting both per-pixel semantic class `labels` and per-object `instance_ids` for potentially dynamic classes), built around **selective instance-level motion verification, adaptive weighting, and per-object motion compensation**:

1. **Threshold-Free $\chi^2_2$ Temporal Motion Verification (`semantic/temporal_filter.py`):** Combines instance priors from **YOLOv8s-Seg** with Stage-1 static-anchor (`~M`) pose estimation, 2/3-frame Mahalanobis $\chi^2_2$ testing augmented by analytical stereo-ray disparity uncertainty $\Delta\Sigma_{\text{ray}, i}$, asymmetric mask morphology (`vote_erosion` + `moving_dilation`), 2-D rigid directional coherence $\kappa_j$, and inter-frame Bayesian Log-Odds memory to separate *moving* vs. *parked* instances without manual pixel thresholds.
2. **Adaptive Soft-Weighting in Motion-Only BA (`semantic_vo/soft_weighting.py`):** Replaces binary `0/1` deletion with a continuous diagonal weight matrix `W` (`w_i ∈ [0.30, 0.95]`) in 2-view Motion-Only (Pose-Only) Hybrid BA.
3. **Decoupled Dual-Gate 6-DoF Motion Compensation (`semantic_vo/motion_compensation.py`):** Estimates rigid-body object motion `T_obj ∈ SE(3)` via core-preferential Kabsch/ICP strictly on validated rigid moving clusters (`car`, `truck`, `bus`, decoupled from boundary halo dilation and bounded to $Z_{\text{med}} \le 28\text{ m}$, $\text{RMSE} \le 0.55\text{ m}$, $\|\mathbf{t}_{\text{obj}}\| \ge 0.08\text{ m}$) and warps dynamic 3D points into pseudo-static BA constraints. Non-rigid classes (`person`) are down-weighted rather than warped.
4. **Semantic Saliency Sampling (`stereo_vo/saliency.py`):** Computes spatial sampling density `ρ(x,y) = α(1 - P_dyn(x,y)) + β‖∇I(x,y)‖` with grid-stratified NMS to maintain uniform static keypoint coverage across the image and improve Hessian conditioning.
5. **Object-Size Depth Prior (`semantic_vo/depth_prior.py`):** Regularizes stereo depth `Z = f·B / d` using semantic bounding-box width priors (`D_sem = f · W_obj / w_bbox`, with `λ‖Depth - D_sem‖²`) to mitigate scale drift.

---

## 2. System Architecture

### 2.1 Processing Pipeline

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     KITTI Rectified Stereo Input                        │
│   data/sequences/<seq>/{image_0,image_1,calib.txt,times.txt} + <seq>.txt│
└───────────────┬───────────────────────────────┬─────────────────────────┘
                │ (async I/O prefetch)          │ (GPU overlap / offline cache)
        ┌───────▼──────────────┐      ┌─────────▼─────────────────────┐
        │ Feature Extraction   │      │ Semantic Segmentation         │
        │ ORB / SIFT / SP      │      │ YOLOv8s-Seg (yolov8s-seg.pt)  │
        │ + Saliency Grid-NMS  │      │ label + conf c(x,y) + inst_id │
        │ ρ = α(1-P_dyn)+β|∇I| │      │ + τ_conf / latency skip guard │
        └───────┬──────────────┘      └─────────┬─────────────────────┘
                │                               │
                │                     ┌─────────▼────────┐
                │                     │ 3-Frame Temporal │
                │                     │ Consistency Check│
                │                     │ Moving vs Parked │
                │                     └─────────┬────────┘
                │                               │
                └──────────┬────────────────────┘
                           ▼
              ┌─────────────────────────┐
              │ Semantic-Aware Stage    │  M1: bypass (baseline.yaml)
              │ semantic_vo/            │  M2-mask: blind delete (mask_only.yaml)
              │ hard_filter.py          │  M2: selective hard (hard_temporal.yaml)
              │ soft_weighting.py       │  M2b: adaptive W (soft_weight.yaml)
              │ motion_compensation.py  │  M3: W + ICP + saliency + depth prior
              │ depth_prior.py          │      (motion_comp.yaml)
              └──────────┬──────────────┘
                         ▼
        ┌─────────────────────────────────┐
        │ Stereo Matching & Triangulation │  BF/FLANN, epipolar check (≤2 px)
        │ Z = f·B / d, optional DepthPrior│  0.5 ≤ Z ≤ 80 m, d ≥ 1 px
        │ Temporal Matching (t-1 ↔ t)     │  ratio 0.75 + P_dyn velocity gate
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Pose Init & Hybrid BA           │  Protected PnP RANSAC
        │ SciPy LM (analytic Jacobian)    │  Huber loss + weighted residuals
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Trajectory, Metrics & Plots     │  poses_pred.txt, metrics.json,
        │ evaluation/{ate,rpe,diagnostics}│  per_frame.csv, run.log, plots
        └─────────────────────────────────┘
```

### 2.2 Motion-Only (Pose-Only) Hybrid Bundle Adjustment Objective

```text
E(T_{t<-t-1}) =
      Σ_{i ∈ static}        w_i · ρ_Huber( ‖ e_reproj(i) ‖² )
    + Σ_{j ∈ compensated}   w_sem(j) · ρ_Huber( ‖ e_reproj(j) ‖² )
    + λ Σ_{k ∈ prior}       ρ_Huber( (Depth(k) - D_semantic(k))² )
```

- **2-view pose-only scope:** Optimizes the 6-DoF relative camera pose `T_{t<-t-1} ∈ SE(3)` per frame against fixed frame-`(t-1)` stereo 3D landmarks (lightweight frame-to-frame Stereo VO without multi-keyframe sliding-window map optimization or loop closure).
- **Static background protection (`~M` vs. `protected_classes`):** With COCO instance-segmentation weights (`yolov8s-seg.pt`), background pixels carry `IGNORE_LABEL = 255`; Stage-1 static-anchor PnP RANSAC protects ego-pose initialization via the complement of the dynamic mask (`~M`, `static_cand = ~on_dyn_kpts`). The `ransac.protected_classes` (`{road, building, pole}`) subset pass serves as an optional hook when dense Cityscapes semantic/panoptic labels (`0, 2, 5`) are supplied.
- When `motion_comp.enabled: false`, the second term vanishes and all kept correspondences enter the soft-weighted first term.
- When `depth_prior.enabled: false` (`λ = 0`), the third term vanishes.
- Geometric verification (`solvePnPRansac` + Huber refinement) is always retained; semantic filtering augments rather than replaces RANSAC.
- If mean dynamic mask confidence falls below `τ_conf` (or segmentation latency exceeds the configured budget when `enforce_latency_budget: true`), semantic filtering is skipped for that frame (`semantic_skipped = True`) and the frame falls back cleanly to geometric-only VO.

### 2.3 Module Map

> **Note on package naming:** Following SLAM convention, `semantic/` denotes the **instance-aware semantic perception** branch (paired against pure geometry in `stereo_vo/`). It runs instance segmentation (`YOLOv8s-Seg`) to emit both per-pixel class `labels` (semantic level) and per-object `instance_ids` (instance level).

| Module | Responsibility | Test Suite |
|---|---|---|
| `stereo_vo/dataset.py` | KITTI stereo sequence loader, `calib.txt` (`P0..P3`, `K, f, B`), GT pose I/O | `tests/test_data.py` |
| `stereo_vo/feature_extraction.py` | Configurable feature extraction (`orb`, `sift`, `superpoint`) | `tests/test_stereo_vo.py` |
| `stereo_vo/saliency.py` | Semantic saliency map `ρ(x,y)` & grid-stratified NMS | `tests/test_stereo_vo.py` |
| `stereo_vo/stereo_matching.py` | Rectified horizontal epipolar left↔right stereo matching | `tests/test_stereo_vo.py` |
| `stereo_vo/triangulation.py` | Stereo depth triangulation `Z = f·B/d` with depth/disparity bounds | `tests/test_stereo_vo.py` |
| `stereo_vo/temporal_matching.py` | Frame-to-frame `left(t-1)↔left(t)` matching with `P_dyn` velocity gate | `tests/test_stereo_vo.py` |
| `stereo_vo/pose_estimation.py` | Protected PnP RANSAC, analytic-Jacobian Hybrid BA, Hessian conditioning | `tests/test_stereo_vo.py` |
| `stereo_vo/pipeline.py` | End-to-end `StereoVOPipeline` (batch `run()` + streaming `step()`), async prefetch & GPU overlap | `tests/test_pipeline.py` |
| `semantic/segmentation.py` | `SemanticSegmenter` (`yolov8s-seg.pt` instance seg → `labels`, `confidence`, `instance_ids`), offline `.npz` cache, skip guard | `tests/test_semantic.py` |
| `semantic/dynamic_mask.py` | LUT-based dynamic mask `M`, confidence map `C`, and probability map `P_dyn` | `tests/test_semantic.py` |
| `semantic/temporal_filter.py` | 3-frame reprojection residual check & instance-level moving/parked voting | `tests/test_semantic_vo.py` |
| `semantic_vo/hard_filter.py` | Blind (`M2-mask`) and selective (`M2`) keypoint filtering with mask dilation | `tests/test_semantic_vo.py` |
| `semantic_vo/soft_weighting.py` | Continuous BA weights `W` via sigmoid / class LUT | `tests/test_semantic_vo.py` |
| `semantic_vo/motion_compensation.py` | Per-instance 6-DoF ICP (`T_obj`) on rigid moving vehicles + point warping | `tests/test_semantic_vo.py` |
| `semantic_vo/depth_prior.py` | Semantic bbox width depth prior `D_sem` regularization | `tests/test_semantic_vo.py` |
| `evaluation/ate.py` | Absolute Trajectory Error (`SE(3)` / `Sim(3)` Umeyama alignment) | `tests/test_evaluation.py` |
| `evaluation/rpe.py` | Unaligned KITTI `t_err [%]` and `r_err [deg/100m]` over `100..800 m` segments | `tests/test_evaluation.py` |
| `evaluation/diagnostics.py` | `inlier_gain`, `hessian_cond`, `scale_drift`, `parked_kept`, `skip_ratio`, `failure_rate` | `tests/test_evaluation.py` |
| `evaluation/trajectory_visualization.py` | 2D BEV Matplotlib & interactive Plotly trajectory plots + keypoint overlays | `tests/test_evaluation.py` |
| `main.py` | Canonical CLI entry point & YAML config schema validator | `tests/test_configs.py` |
| `app.py` | Interactive Streamlit dashboard (live playback, semantic overlays, run comparison) | — |

---

## 3. Data, Configuration & Interface Contracts

### 3.1 Dataset Layout (KITTI Odometry)

Supports both standard KITTI multi-sequence layout (`data/sequences/<seq>/`) and legacy single-sequence layout (`data/`):

- **Stereo pairs:** `image_0/*.png`, `image_1/*.png` (rectified grayscale, ~1241×376, ~10 Hz).
- **Calibration (`calib.txt`):** `P0..P3` (`3×4` projection matrices); `f = P0[0,0]`, `cx = P0[0,2]`, `cy = P0[1,2]`, `B = (P0[0,3] - P1[0,3]) / f ≈ 0.537 m`.
- **Ground truth:** `data/sequences/<seq>.txt` (`N × 12` row-major `[R|t]` matrices for sequences `00–10`, `T_0 = I`).
- **Dynamic classes:** `D = {person, car, truck, bus, motorcycle, bicycle}`.

### 3.2 CLI Contract (`main.py`)

```powershell
python main.py `
  --config configs/<name>.yaml `
  --seq data/sequences/09 `
  --out experiments/<run_id> `
  [--frames 0:500] `
  [--offline-masks data/masks/09] `
  [--no-compensation] `
  [--seed 42] `
  [--dry-run]
```

### 3.3 Configuration Schema (`configs/*.yaml`)

Validated automatically on load by `main.py:validate_config_schema`:

- `feature`: `type` (`orb` | `sift` | `superpoint`), `nfeatures`, `scaleFactor`, `nlevels`, `nms_radius`
- `saliency`: `enabled`, `alpha`, `beta`
- `matcher`: `type` (`bf` | `flann`), `ratio`, `max_epipolar_diff`
- `triangulation`: `min_disparity`, `min_depth`, `max_depth`
- `ransac`: `iters`, `reproj_thresh`, `confidence`, `protected_classes`
- `semantic`: `enabled`, `model` (`yolov8s-seg.pt`), `classes`, `threshold`, `dilation`, `tau_conf`, `tau_motion`, `temporal_window`, `mode` (`none` | `mask_only` | `hard_temporal` | `soft_weight` | `motion_comp`), plus threshold-free unified motion keys (`relative_motion`, `relative_mode`, `chi2_thresh`, `min_static_anchors`, `min_sigma_px`, `depth_cov_enabled`, `disparity_sigma_px`, `depth_far_m`, `depth_far_alpha`, `fallback_sigma_px`, `vote_erosion`, `moving_dilation`, `coherence_enabled`, `log_odds_enabled`)
- `soft_weight`: `enabled`, `alpha`, `table`
- `motion_comp`: `enabled`, `icp_iters`, `rigid_classes`, plus decoupled ICP quality gates (`decouple_icp_gate`, `max_icp_depth_m`, `max_icp_rmse_m`, `min_obj_translation_m`, `prefer_core_icp`)
- `depth_prior`: `enabled`, `lambda`, `object_widths`
- `evaluation`: `align` (`none` | `se3` | `sim3`)

### 3.4 Experiment Output Contract (`experiments/<run_id>/`)

Each pipeline run writes:
- `config.yaml` — resolved run configuration
- `poses_pred.txt` — predicted trajectory (`N × 12` KITTI format)
- `metrics.json` — `ate`, `rpe`, `diagnostics`, `runtime` breakdown, plus reproducibility metadata (`git_commit`, `config_sha256`, `seed`, `hardware`, `package_versions`)
- `per_frame.csv` — per-frame telemetry (`frame`, timings, `n_inliers`, `mask_ratio`, `moving_ratio`, `parked_kept`, `hessian_cond`, `w_mean`, `semantic_skipped`)
- `run.log` — execution log

---

## 4. Methods Under Test & Evaluation Protocol

All five methods share identical non-semantic frontend/backend parameters (`ORB`, `nfeatures=2000`, Grid-Stratified NMS, `BFMatcher` ratio `0.75`, `solvePnPRansac`, Huber BA, fixed seed `42`) so benchmark deltas isolate the semantic stage:

| ID | Method | Config | Semantic Seg | Temporal Check | Weighting / Compensation |
|---|---|---|---|---|---|
| **M1** | Geometric Baseline | `configs/baseline.yaml` | Off | Off | None (Huber BA only) |
| **M2-mask** | Blind Mask Replay (`DS-SLAM`/`DynaSLAM` style) | `configs/mask_only.yaml` | `yolov8s-seg.pt` | Off | Blind drop (`M == 1`) |
| **M2** | Selective Temporal Hard Filter | `configs/hard_temporal.yaml` | `yolov8s-seg.pt` | 3-frame residual | Drop moving only (keeps parked cars) |
| **M2b** | Adaptive Soft-Weighting | `configs/soft_weight.yaml` | `yolov8s-seg.pt` | 3-frame residual | Continuous diagonal `W` in BA |
| **M3** | Full Hybrid BA | `configs/motion_comp.yaml` | `yolov8s-seg.pt` | 3-frame residual | `W` + 6-DoF ICP warp + saliency + depth prior |

### Evaluation Metrics

- **ATE (`evaluation/ate.py`):** Umeyama `SE(3)` alignment (no scale correction by default) → `rmse`, `mean`, `median`, `std`, `max`, `min` [m].
- **RPE (`evaluation/rpe.py`):** Unaligned KITTI devkit convention over `100..800 m` segments → `t_err [%]` and `r_err [deg/100m]`.
- **Diagnostics (`evaluation/diagnostics.py`):** `mean_inliers`, `inlier_gain`, `hessian_cond`, `scale_drift`, `mask_ratio`, `moving_ratio`, `parked_kept`, `skip_ratio`, `failure_rate` (`n_inliers < 20`).
- **Runtime:** Per-stage wall-clock breakdown (`t_feat`, `t_seg`, `t_match`, `t_tri`, `t_pose`, `t_ba`, `t_total`) and `FPS`.

---

## 5. KITTI 00–10 Benchmark Summary

Full unified benchmark results across all 11 KITTI Odometry ground-truth sequences (`00–10`) are recorded in [`result_new.csv`](../result_new.csv), fixed-threshold (`2.5 px`) baseline results in [`result.csv`](../result.csv), and side-by-side statistical comparisons in [`kitti_00_10_comparison.ipynb`](../kitti_00_10_comparison.ipynb).

### Aggregate Mean — 10 Urban / Suburban Sequences (`00, 02–10`, excluding highway `01`)

| Method | ATE RMSE (m) ↓ | RPE `t_err` (%) ↓ | RPE `r_err` (°/100m) ↓ | Scale Drift ↓ | Mean Inliers ↑ | Parked Kept | VO Backend FPS* ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1** (`baseline`) | 10.48 | 1.874 | 0.962 | 0.0065 | 125.2 | 0.000 | **23.5** |
| **M2-mask** (`mask_only`) | 10.76 | 1.904 | 0.971 | 0.0068 | 121.6 | 0.000 | 20.6 |
| **M2** (`hard_temporal`, Unified) | 10.83 *(11-seq: **23.75**)* | 1.918 *(11-seq: **3.349**)* | 0.963 | 0.0065 | 125.7 | 0.034 | 19.0 |
| **M2b** (`soft_weight`, Unified) | 10.52 | 1.892 | 0.955 | 0.0065 | 126.9 | **0.034** | 18.2 |
| **M3** (`motion_comp`, Unified) | **9.51** | **1.824** | **0.948** | **0.0055** | **127.0** | 0.031 | 18.0 |

> **\*Runtime Measurement Disclosure:** Reported `VO Backend FPS` (`18.0–23.5 FPS`) measures the complete Stereo VO + $\chi^2_2$ temporal filter + ICP/BA backend under normalized hot-cache CPU conditions using precomputed `.npz` masks (`t_seg ≈ 0.1 ms`), with exact stopwatch timers (`t_pose` for Stage-1/Stage-2 PnP RANSAC and `t_ba` for SciPy LM refinement). Running `yolov8s-seg.pt` live inline adds `~6–12 ms/frame` on discrete CUDA GPUs (FP16) or `~60–110 ms/frame` on CPU-only execution.

### Key Takeaways & External Positioning

- **Unified threshold-free `M3` achieves best urban accuracy:** Across the 10 urban/suburban sequences (`00, 02–10`), unified `M3` reduces mean ATE RMSE by **9.3%** vs. `M1` (`10.48 → 9.51 m`), **11.6%** vs. `M2-mask` (`10.76 → 9.51 m`), and **2.2%** vs. fixed-threshold `2.5 px` `M3` (`9.72 → 9.51 m`, cutting KITTI `02` from `32.00 → 29.99 m` and KITTI `06` from `4.75 → 4.51 m`) with zero manual pixel thresholds.
- **Unified `M2` leads the full 11-sequence (`00–10`) mean:** Across all 11 sequences including highway `01`, unified `M2` achieves the lowest overall mean ATE (`23.75 m` vs. `24.04 m` for `M2-mask` and `27.00 m` for `M1`) and lowest `t_err` (`3.349%`), cutting KITTI `09` ATE by `11.7%` (`12.10 → 10.68 m`).
- **Positioning vs. external KITTI baselines:** As a pure frame-to-frame 2-view Python Stereo VO (no local map BA or loop closure), `M3` (`1.824%` urban `t_err`) outperforms classic C++ frame-to-frame stereo visual odometry (`VISO2-S ≈ 2.44% t_err`), while multi-keyframe C++ SLAM systems (`ORB-SLAM2 Stereo` / `DynaSLAM` with sliding-window local map BA) reach `~0.7–1.1% t_err`.
- **Highway degeneracy (KITTI `01`):** High-speed, low-texture highway frames yield very few stereo ORB matches (`~35 inliers/frame`, failure rate `37–40%`), motivating KLT optical-flow tracking or velocity-guided projection search in future work.

---

## 6. References

- Hartley, R. & Zisserman, A. *Multiple View Geometry in Computer Vision*, 2nd ed., 2003.
- Triggs, B. et al. *Bundle Adjustment — A Modern Synthesis*, ICCV 2000.
- Geiger, A., Lenz, P. & Urtasun, R. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012.
- Sturm, J. et al. *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.
- Yu, C. et al. *DS-SLAM: A Semantic Visual SLAM towards Dynamic Environments*, IROS 2018.
- Bescós, B. et al. *DynaSLAM: Tracking, Mapping and Inpainting in Dynamic Scenes*, RA-L 2018.
