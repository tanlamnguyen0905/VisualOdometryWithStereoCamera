# Project Definition & Master Specification — Semantic-Aware Robust Stereo Visual Odometry in Dynamic Environments

> **Source:** `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` (2026) — Nguyen Lam Tan / TS. Nguyen Thanh Tuan, Computer Vision track.  
> **Version:** 0.2.0 (Consolidated Specification, Requirements & Evaluation Plan)  
> **Companion docs:** [`THEORY_NOTE.md`](./THEORY_NOTE.md) (mathematical derivations) · [`TASK.md`](./TASK.md) (16-week roadmap, implementation checklist & quick commands)

---

## 1. Executive Summary & v0.2.0 Evolution

### 1.1 Problem Context

**Visual Odometry (VO)** estimates camera ego-motion (`T ∈ SE(3)`, `R ∈ SO(3)`, `t ∈ R³`) from consecutive stereo frames (`Z = f·B / d`) and is foundational for autonomous driving, robotics, and GPS-denied navigation. Classical Stereo VO assumes most observed features belong to a static scene and relies on RANSAC plus robust M-estimators (Huber / Tukey) to reject outliers.

In urban traffic this assumption breaks: features on cars, buses, motorcycles, bicycles, and pedestrians introduce **systematic, clustered outliers** (often 40–50% of keypoints). Because an entire moving vehicle moves coherently as a rigid body, its features are geometrically self-consistent, dominating the Levenberg–Marquardt Hessian and pulling the pose estimate (especially translation) off-centre (see [`THEORY_NOTE.md §5.4–§6`](./THEORY_NOTE.md)).

Conversely, **naive hard-masking** (e.g., `DS-SLAM` / `DynaSLAM` blind deletion of every `Car/Person` pixel) discards 40–50% of features in dense urban scenes, including **parked cars** that are valid static landmarks, leading to poor Hessian conditioning and degraded rotation accuracy.

### 1.2 Core Thesis & v0.2.0 Shift (From Removal to Compensation)

This project builds a **Semantic-Aware Stereo Visual Odometry** system that adopts **Selective Motion Compensation + Adaptive Weighting**:
* **Semantics gives class prior**, while **geometry gives motion state** (3-frame reprojection residual over `t-2..t`).
* **Parked cars** are retained 100% as static landmarks.
* **Truly moving rigid objects** are either down-weighted via a diagonal confidence matrix `W` in Bundle Adjustment (`Σ w_i ‖e_i‖²`) or **compensated** via per-object 6-DoF ICP (`X_comp = T_obj⁻¹ · X_dyn`) into pseudo-static constraints.
* **Research stance (`proposal §10`):** The project does *not* presuppose semantics always wins; it evaluates *whether*, *when*, and *at what computational cost* selective weighting and motion compensation outperform both geometric-only VO and blind mask-removal baselines (`DS-SLAM` / `DynaSLAM`).

### 1.3 v0.1.0 vs. v0.2.0 Summary Table (Proposal Delta)

| Aspect | v0.1.0 (Naive Proposal) | v0.2.0 (Expert Upgrade) | Requirement / Eval Link | RQ |
|---|---|---|---|---|
| **Outlier model** | Random sparse outliers → Huber handles | **Clustered systematic** → Huber pulled off-centre → class prior + motion state | [`THEORY_NOTE.md §5.4–§6`](./THEORY_NOTE.md) | RQ1 |
| **Filter logic** | `M(x,y)==1 → delete` (blind) | `M(x,y)==1` **and** 3-frame residual `> τ_motion` → moving; keep parked 100% (§4.3-1) | `FR-14, FR-15` | RQ2 |
| **Bundle Adjustment** | Binary keep/delete then RANSAC | Diagonal `W` with `w_i = σ(k(c_i-0.5))` or class LUT; minimise `Σ w_i‖e_i‖²` (§4.4) | `FR-16` | RQ3 |
| **Lost inliers** | 40–50% discarded → `r_err` degrades | **Motion compensation**: per-object 6-DoF `T_obj` via ICP, `X_comp = T_obj⁻¹·X` → inliers **+20%** (§4.3-3) | `FR-17` | RQ4 |
| **Feature sampling** | Uniform ORB by response → cars dominate | **Saliency sampling** `ρ(x,y)=α(1-P_dyn)+β‖∇I‖` forces uniform static coverage (§4.3-4) | `FR-5` | RQ6 |
| **Scale drift** | Pure stereo `Z=fB/d` drifts under occlusion | **Depth prior** `λ Σ ‖Depth - D_sem‖²` from semantic bbox width (car≈1.8 m, person≈1.7 m) (§4.3-5) | `FR-18` | RQ7 |
| **BA objective** | `Σ‖e‖²` + Huber on inliers | **Hybrid** `E = Σ_static‖e‖² + Σ_comp w‖e‖² + λΣ‖Depth-D_sem‖² + robust` (§4.4) | `FR-21` | RQ3–7 |
| **Segmentation** | Generic DeepLabV3+ | **YOLOv8-Seg / Fast-SCNN** real-time (`≤40 ms`) + confidence `c(x,y)` + frame-skip if `c < τ_conf` | `FR-10..FR-13`, `NFR-2` | RQ5 |
| **Features & Init** | ORB/SIFT; PnP on all features | **SuperPoint** primary (ORB fallback); **Protected 5-point RANSAC** on `{Road,Building,Pole}` | `FR-4, FR-9` | RQ5 |
| **Dataset & Baselines** | 1 sequence; M1 vs M2/M3 | **KITTI 00–10 (focus 09–10)** + **DS-SLAM/DynaSLAM mask-only replay (`M2-mask`)** | `DR-1`, `IR-6`, §6.1–§6.2 | RQ3–4 |
| **Metrics & Ablations** | `ATE, RPE, runtime`; `A1–A5` | `+ inlier_gain, hessian_cond, scale_drift, skip_ratio, split r_err`; **`A1–A8`** | `FR-22..FR-27`, §6.3, §6.6 | RQ4, RQ6–7 |

---

## 2. Objectives & Research Questions

### 2.1 General Objective (`proposal §2.1`)

Build and evaluate a Stereo VO system augmented with Semantic Segmentation to reduce the impact of dynamic objects and improve accuracy and stability of camera trajectory estimation **without discarding useful static structure**.

### 2.2 Specific Objectives (`O1–O10`) & Deliverables (`D1–D10`)

| Obj | Deliverable | Description | Maps to Requirements / Section |
|---|---|---|---|
| **O1** | **D1** | Build a Stereo VO baseline (`stereo_vo/`) with protected 5-point RANSAC init. | `FR-1..FR-9` |
| **O2** | **D2** | Integrate real-time segmentation (**YOLOv8-Seg / Fast-SCNN**) outputting dynamic mask + confidence `c(x,y)`. | `FR-10..FR-13` |
| **O3** | **D3** | **Temporal consistency filter**: separate parked vs. moving instances via 3-frame geometric residual. | `FR-14, FR-15` |
| **O4** | **D4** | **Adaptive soft-weighting in BA** (`W`) + **Semantic saliency sampling** (`ρ(x,y)`). | `FR-5, FR-16` |
| **O5** | **D5** | **Motion compensation** (stretch/breakthrough): per-object 6-DoF ICP → warp → pseudo-static BA constraints. | `FR-17` |
| **O6** | **D4** | Enforce uniform static coverage via saliency `ρ(x,y)=α(1-P_dyn)+β‖∇I‖` to improve Hessian conditioning. | `FR-5` |
| **O7** | **D8** | **Depth prior** via object size regularisation `λ‖Depth - D_sem‖²` to tame stereo scale drift. | `FR-18` |
| **O8** | — | Combine all stages with geometric verification (RANSAC) and Hybrid BA `E` without replacing RANSAC. | `FR-19..FR-21` |
| **O9** | **D6** | Evaluation pipeline (`ATE, RPE, t_err, r_err, runtime, inlier_gain, hessian_cond, scale_drift`). | `FR-22..FR-27`, §6.3 |
| **O10** | **D7, D9, D10** | Experiment logs, `DS-SLAM/DynaSLAM` comparison, Pareto plots, `docs/`, and final ICRA/IROS-framed report. | `FR-28..FR-31`, §6.5–§6.8 |

### 2.3 Research Questions (`RQ1–RQ7`)

| ID | Research Question | Primary Method & Ablation Comparison |
|---|---|---|
| **RQ1** | How do clustered systematic dynamic outliers affect pose (`t_err` vs `r_err`) compared to random outliers? | `M1` vs `M2` on high-dynamic (`09–10`) vs control (`00/02`); [`THEORY_NOTE.md §6`](./THEORY_NOTE.md) |
| **RQ2** | Can semantics *plus* 3-frame temporal geometry reliably separate parked vs. moving instances (keeping 100% of parked cars)? | `M2` (selective) vs `M2-mask` (blind delete) + Ablations `A1, A2` |
| **RQ3** | Does adaptive soft-weighting `Σ w_i‖e_i‖²` outperform hard removal in `ATE/RPE` and inlier count? | `M2b` vs `M2` vs `M2-mask` + Ablation `A4` |
| **RQ4** | Does per-object motion compensation (ICP warp → pseudo-static) improve rotation accuracy (`r_err`) and Hessian conditioning over removal? | `M3` vs `M2b` vs `M2-mask` + Ablation `A8` |
| **RQ5** | What is the runtime vs. accuracy Pareto frontier when adding Fast-SCNN/YOLOv8-Seg + SuperPoint vs. ORB? | Online vs. offline runtime breakdown + Ablations `A3, A4, A5` |
| **RQ6** | Does semantic saliency sampling `ρ(x,y)` reduce degeneracy (e.g., highway) and improve `t_err` / `hessian_cond`? | Ablation `A6` (`α, β` sweep) |
| **RQ7** | Does object-size depth prior `λ‖Depth - D_sem‖²` reduce scale drift compared to pure stereo triangulation? | Ablation `A7` (`λ` sweep) |

---

## 3. Scope, Tech Stack & Data Specification

### 3.1 Scope & Explicit Non-Goals (`CR-1..CR-6`)

* **In Scope:** Rectified RGB/grayscale stereo sequences (`KITTI Odometry 00–10`, focus `09–10`); dynamic classes `D = {person, car, truck, bus, motorcycle, bicycle}`; static protected init classes `{road, building, pole}`; pretrained **YOLOv8-Seg / Fast-SCNN** (19 Cityscapes classes); frame-to-frame Stereo VO with local/windowed Hybrid BA; comparison against geometric-only (`M1`) and blind mask-removal (`M2-mask` DS-SLAM/DynaSLAM replay).
* **Out of Scope / Constraints (`CR-1..CR-6`):**
  * `CR-1`: No full SLAM loop-closure or global map in v1 (BA is local/windowed only).
  * `CR-2`: No training segmentation from scratch — pretrained weights only (fine-tuning is optional stretch).
  * `CR-3`: No LiDAR or IMU fusion in base scope.
  * `CR-4`: Single machine CPU + optional CUDA; CUDA auto-detected; offline mask mode (`data/masks/`) must run CPU-only.
  * `CR-5`: Git hygiene per [`TASK.md §4`](./TASK.md) (conventional commits, feature branches, PR review).
  * `CR-6`: Global Hybrid BA `E` must be backward-compatible: disabling `motion_comp` or `depth_prior` yields valid weighted BA (`FR-21`).

### 3.2 Tech Stack & Dependencies (`requirements.txt`)

| Layer | Choice | Pinned / Target Package (`requirements.txt`) |
|---|---|---|
| Language | Python 3.10+ | `pyproject.toml` / `requirements.txt` |
| Deep Learning / Seg | PyTorch + Ultralytics **YOLOv8-Seg** (primary) / **Fast-SCNN** | `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`, `ultralytics==8.4.104` |
| Feature Extraction | **SuperPoint** (primary) or **ORB / SIFT** fallback | `opencv-python==5.0.0.93`, optional `kornia>=0.7.0` / `torch.hub` |
| Geometry, ICP & BA | OpenCV (`solvePnPRansac`, `findEssentialMat`), SciPy LM (`least_squares`), Open3D / SciPy `cKDTree` ICP | `numpy==2.5.1`, `scipy==1.18.0`, optional `open3d>=0.17.0` |
| Config, Viz & Test | PyYAML, Matplotlib, pytest, ruff | `PyYAML==6.0.3`, `matplotlib==3.11.1`, `pytest==9.1.1`, `ruff` |

### 3.3 Dataset & Data Requirements (`DR-1..DR-7`)

The workspace `data/sequences/` contains the KITTI Odometry stereo sequences (`00–21`) and ground-truth poses (`00.txt–10.txt`):

| ID | Item / Rule | Path / Spec | Verification Note |
|---|---|---|---|
| **DR-1** | **KITTI Odometry 00–10** | `data/sequences/<seq>/{image_0,image_1,calib.txt,times.txt}` + GT `data/sequences/<seq>.txt` | **Primary focus: `09` (1591 frames) & `10` (1201 frames)** (highest moving-car density); **Control: `00` (4541 frames) or `02`** (low/medium dynamic). |
| **DR-2** | **Stereo Images** | `image_0/*.png`, `image_1/*.png` (`~1241×376` PNG) | Assumed **rectified**; no extra rectification during evaluation. Timestamps in `times.txt` (`Δt ≈ 0.103 s`, ~10 Hz). |
| **DR-3** | **Calibration (`calib.txt`)** | `P0..P3` (`3×4` projection matrices) | `f = P0[0,0] ≈ 707.09 px`, `cx = P0[0,2]`, `cy = P0[1,2]`, baseline `B = (P0[0,3] - P1[0,3]) / f ≈ 0.537 m`. |
| **DR-4** | **Ground-Truth Poses** | `data/sequences/<seq>.txt` (or `<seq>/poses.txt`) | `N` lines × 12 floats (row-major `3×4` `[R\|t]`) → convert to `4×4` `SE(3)` by appending `[0,0,0,1]`; `T_0 = I` is origin. |
| **DR-5** | **Git Ignore** | `data/`, `datasets/`, `data/masks/`, `checkpoints/`, `experiments/*/` | Excluded from version control via `.gitignore`. |
| **DR-6** | **Semantic Classes** | Dynamic `D` vs. Protected Static `S_init` | `D = {person, car, truck, bus, motorcycle, bicycle}`; `S_init = {road, building, pole}` (configurable in YAML). |
| **DR-7** | **Graceful Fallback** | `main.py:validate_sequence` | Supports both `data/sequences/<seq>` and legacy single-sequence `data/{image_0,image_1,calib.txt,poses.txt,times.txt}`. |

---

## 4. System Architecture, 5 Strategic Directions & Hybrid BA

### 4.1 Logical Pipeline (v0.2.0 Real-Time GPU / Offline Cache)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Input                                      │
│   data/sequences/<seq>/{image_0,image_1,calib.txt,times.txt} + <seq>.txt│
└───────────────┬───────────────────────────────┬─────────────────────────┘
                │                               │
        ┌───────▼──────────────┐      ┌─────────▼─────────────────────┐
        │ Feature Tracking     │      │ Semantic Module               │
        │ SuperPoint (primary) │      │ YOLOv8-Seg / Fast-SCNN        │
        │ or enhanced ORB      │      │ 19 Cityscapes classes         │
        │ + saliency sampler   │      │ label + confidence c(x,y)     │
        │ ρ = α(1-Pdyn)+β·Grad │      └─────────┬─────────────────────┘
        │ stereo_vo/           │                │
        │ feature_extraction   │      ┌─────────▼────────┐
        └───────┬──────────────┘      │ Temporal Check   │
                │                     │ 3-frame residual │
                │                     │ Car move Dyn:Stat│
                │                     └─────────┬────────┘
                │                               │
                └──────────┬────────────────────┘
                           ▼
              ┌─────────────────────────┐
              │ Semantic-Aware Stage    │  M1: bypass (baseline.yaml)
              │ semantic_vo/            │  M2-mask: blind delete (mask_only.yaml)
              │ hard_filter.py (M2)     │  M2: hard + temporal (hard_temporal.yaml)
              │ soft_weighting.py (M2b) │  M2b: soft W (soft_weight.yaml)
              │ motion_comp.py (M3)     │  M3: + ICP warp + ρ + λ (motion_comp.yaml)
              └──────────┬──────────────┘
                         ▼
        ┌─────────────────────────────────┐
        │ Stereo Matching  stereo_matching│  masked/saliency-aware
        │ Triangulation    triangulation  │  Z=fB/d, ± depth prior (FR-18)
        │ Temporal Matching temporal_*    │  skip high-velocity class
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Pose Init (protected set)       │
        │ 5-point RANSAC on               │
        │ {Road, Building, Pole} only     │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Motion Compensation (per object)│
        │ ICP 6-DoF T_obj, warp 3D →      │
        │ pseudo-static                   │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Full BA — hybrid E (§4.4)       │
        │ Σ_static ||e||² + Σ_comp w·||e||²│
        │ + λ Σ ||Depth-D_sem||²          │
        │ + robust Huber/Tukey            │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Trajectory + Evaluation         │
        │ evaluation/{ate,rpe,diagnostics}│
        │ + trajectory / Pareto plots     │
        └─────────────────────────────────┘
```

* **Latency & Confidence Guard (`FR-13`, `NFR-2`, `NFR-7`):** If `t_seg > 40 ms` budget or `mean(C[M==1]) < τ_conf`, skip semantic filtering for that frame, fall back to geometric-only VO, and log `semantic_skipped=True`.

### 4.2 Physical Code Map & Traceability Matrix

| Logical Block | Module / File(s) | Priority | Requirement IDs | Planned Test |
|---|---|---|---|---|
| Data & calibration loader | `main.py`, `stereo_vo/` or `experiments/` loader | `M` | `FR-1..FR-3`, `DR-1..DR-7` | `tests/test_data.py` |
| Feature extraction + saliency | `stereo_vo/feature_extraction.py`, `stereo_vo/saliency.py` (new) | `M` | `FR-4, FR-5` | `tests/test_stereo_vo.py` |
| Stereo matching (masked) | `stereo_vo/stereo_matching.py` | `M` | `FR-6` | `tests/test_stereo_vo.py` |
| Triangulation + depth prior hook | `stereo_vo/triangulation.py` | `M` | `FR-7` | `tests/test_stereo_vo.py` |
| Temporal matching | `stereo_vo/temporal_matching.py` | `M` | `FR-8` | `tests/test_stereo_vo.py` |
| Pose estimation + Protected RANSAC + BA | `stereo_vo/pose_estimation.py` | `M` | `FR-9, FR-20, FR-21` | `tests/test_stereo_vo.py` |
| Real-time segmentation + cache + skip | `semantic/segmentation.py` | `M` / `S` | `FR-10, FR-12, FR-13` | `tests/test_semantic.py` |
| Dynamic mask + confidence map | `semantic/dynamic_mask.py` | `M` | `FR-11` | `tests/test_semantic.py` |
| 3-frame temporal consistency filter | `semantic/temporal_filter.py` (new) | `M` | `FR-14` | `tests/test_semantic_vo.py` |
| Selective & mask-only hard filter | `semantic_vo/hard_filter.py` | `M` | `FR-15, FR-19` | `tests/test_semantic_vo.py` |
| Adaptive soft-weighting (`W`) | `semantic_vo/soft_weighting.py` | `S` | `FR-16, FR-19` | `tests/test_semantic_vo.py` |
| Per-object ICP motion compensation | `semantic_vo/motion_compensation.py` (new) | `C` | `FR-17, FR-19` | `tests/test_semantic_vo.py` |
| Object-size depth prior | `semantic_vo/depth_prior.py` (new) | `C` | `FR-18` | `tests/test_semantic_vo.py` |
| ATE, RPE, Diagnostics & Visualization | `evaluation/ate.py`, `evaluation/rpe.py`, `evaluation/diagnostics.py` (new), `evaluation/trajectory_visualization.py` (new) | `M` / `S` | `FR-22..FR-27` | `tests/test_evaluation.py` |
| Configs, CLI & Baseline Runner | `configs/*.yaml`, `main.py`, `scripts/run_baselines.sh`, `scripts/plot_pareto.py` | `M` | `FR-28..FR-31`, `IR-1..IR-6` | `tests/test_configs.py` |

### 4.3 Five Strategic Directions (Implementation Guide: Order `1 → 2 → 4 → 5 → 3`)

| # | Direction & Priority | Mathematical / Algorithmic Spec | Config Keys & Target Gain |
|---|---|---|---|
| **1** | **Temporal Consistency Check** (`FR-14`, `M`, Easy — *do 1st*) | For pixel `p` in `M ∈ {Car, Person, ...}`, compute 3-frame reprojection residual `e = ‖π(T·X_{t-2}) - x_t‖` over `t-2..t` (skip `t-1→t` to avoid velocity coupling). If `e > τ_motion` → *Moving*, else *Static* (parked car kept 100%). | `semantic.tau_motion`, `temporal.window: 3` in `hard_temporal.yaml`. Gain: `t_err` ↓, 0% parked cars falsely deleted. |
| **2** | **Soft-Weighting in BA** (`FR-16`, `S` Target, Medium — *do 2nd*) | Build diagonal `W` with `w_i = sigmoid(k·(c_i - 0.5))` or class LUT (`road: 0.95, building: 0.95, pole: 0.90, parked_car: 0.90, pedestrian: 0.50, moving_car: 0.30`). Scale Jacobian row by `√w_i` in LM; keep Huber scaling. | `soft_weight.alpha`, `soft_weight.table` in `soft_weight.yaml`. Gain: `ATE`, `RPE-rot`, better Hessian conditioning vs hard drop. |
| **4** | **Semantic Saliency Sampling** (`FR-5`, `M`, Medium — *do 3rd*) | Compute spatial sampling density `ρ(x,y) = α·(1 - P_dyn(x,y)) + β·‖∇I(x,y)‖` normalised; sample `nfeatures` via `ρ`-weighted NMS to force uniform coverage on `Road/Building/Pole` and suppress dense car clusters. | `saliency.alpha`, `saliency.beta`. Gain: static spatial variance ↑≥30%, `hessian_cond` ↓ on highway. |
| **5** | **Depth Prior via Object Size** (`FR-18`, `C`, Medium-Hard — *do 4th*) | Estimate depth prior `D_sem = f · W_obj / w_bbox` (`W_obj ≈ 1.8 m` car, `1.7 m` person, `w_bbox` in px); add regulariser `λ Σ ‖Depth - D_sem‖²` to stereo disparity/depth refinement. | `depth_prior.lambda` (`0, 0.01, 0.1, 1.0`). Gain: `scale_drift` ↓ under occlusion. |
| **3** | **Motion Compensation** ⭐ (`FR-17`, `C` Breakthrough, Hard — *do 5th*) | Extract connected components of `M_moving` → 3D clusters `Pts_{t-1}, Pts_t` → estimate 6-DoF `T_obj ∈ SE(3)` via ICP (`open3d` or `scipy.spatial.cKDTree` + SVD). Warp `X_comp = T_obj⁻¹ · X_dyn` into pseudo-static BA term `Σ_comp w_sem‖e‖²`. Rigid `Car/Truck/Bus` only; non-rigid `Person` down-weighted (`w=0.5`), never warped. | `motion_comp.enabled`, `motion_comp.icp_iters` in `motion_comp.yaml`. Gain: inliers **+20%** vs blind mask, `r_err` **↓≥15%** on KITTI 09. |

### 4.4 Hybrid Bundle Adjustment Objective (`FR-21`)

```
E(T_cam, T_obj, X) =
      Σ_{i ∈ static}        ρ_Huber( ‖ e_reproj(i) ‖²_Σ )
    + Σ_{j ∈ compensated}   w_sem(j) · ρ_Huber( ‖ e_reproj(j) ‖²_Σ )
    + λ Σ_{k ∈ prior}       ‖ Depth(k) - D_semantic(k) ‖²
```

* `e_reproj`: stereo + temporal reprojection residual (see [`THEORY_NOTE.md §4 & §6.4`](./THEORY_NOTE.md)).
* Fallback rules (`CR-6`): if `motion_comp` (`FR-17`) is disabled, the second term reduces to soft-weighted residuals `Σ w_i ρ(‖e_i‖²)`; if `depth_prior` (`FR-18`) is disabled (`λ = 0`), the third term vanishes.
* Jacobian includes optional object-velocity block `∂e/∂v_obj` if `T_obj` is jointly refined.

---

## 5. System Requirements (`FR`, `NFR`, `IR`)

> **Conventions:** Priority `M` = Must (Minimum), `S` = Should (Target), `C` = Could (Stretch). Verification: `I` = Inspection, `D` = Demonstration, `T` = Test, `E` = Evaluation run.

### 5.1 Functional Requirements (`FR-1..FR-31`)

#### Data Ingestion & Calibration (`FR-1..FR-3`)

| ID | Pri | Requirement | Acceptance Criterion | Verify | Module |
|---|---|---|---|---|---|
| **FR-1** | `M` | Load rectified stereo sequence from `data/sequences/<seq>/image_0/*.png` + `image_1/*.png` (or flat `data/image_0/*.png`) ordered by `times.txt`. | Sequence loads without frame drop; ordering matches `times.txt` (`main.py:validate_sequence`). | `T, D` | `main.py` / loader |
| **FR-2** | `M` | Parse `calib.txt` (`P0..P3` `3×4`) and expose `K, f, cx, cy, B`. | `P0[0,0]==f`, `B = (P0[0,3]-P1[0,3])/f` within `1e-6`; `P2/P3` consistent. | `T` | calibration loader |
| **FR-3** | `M` | Parse ground truth `data/sequences/<seq>.txt` (or `poses.txt`, `N×12` floats = `3×4` `[R\|t]`) into `4×4` `SE(3)` poses. | `N×12` → `N` `4×4` matrices; `T_0 == I`. | `T` | `evaluation/` helpers |

#### Stereo VO Baseline with Saliency & Protected Init (`FR-4..FR-9`)

| ID | Pri | Requirement | Acceptance Criterion | Verify | Module |
|---|---|---|---|---|---|
| **FR-4** | `M` | **Feature extraction** with configurable detector: `SuperPoint` (primary) or `ORB`/`SIFT` fallback (`nfeatures, scaleFactor, nlevels, nms_radius` in YAML). | On KITTI frame: `nfeatures=2000` → `≥500` keypoints, valid descriptors; YAML switch works. | `T, E` | `stereo_vo/feature_extraction.py` |
| **FR-5** | `M` | **Semantic saliency sampling** `ρ(x,y)=α·(1-P_dyn(x,y)) + β·‖∇I(x,y)‖` to enforce uniform static coverage on `Road/Building/Pole`. | Highway frame: feature spatial variance on `Road` > naive baseline by `≥30%`; `α, β` in YAML. | `T` | `stereo_vo/saliency.py` |
| **FR-6** | `M` | **Stereo matching** left↔right with epipolar/disparity check, masked/saliency-aware (`BFMatcher`/`FLANN`, ratio `0.75`, optional L-R check). | `≥60%` of retained keypoints get stereo match `d > 0`; uses `f, B` from `calib.txt`. | `T` | `stereo_vo/stereo_matching.py` |
| **FR-7** | `M` | **Triangulation / depth**: recover 3D via `Z = f·B/d`, `X=(u-cx)Z/f`, `Y=(v-cy)Z/f` or `cv2.triangulatePoints`. Reject `Z≤0`, `Z>80m`, `d<1px`. Include hook for `FR-18`. | For `d=10, f=707, B≈0.54 → Z≈38m` within `1%`; rejects invalid depths. | `T` | `stereo_vo/triangulation.py` |
| **FR-8** | `M` | **Temporal matching** `left(t)↔left(t+1)` with descriptor ratio test + `P_dyn`-averaged velocity gate. | Tracks span `≥2` frames; `≥100` 3D–2D correspondences/pair on KITTI city. | `T` | `stereo_vo/temporal_matching.py` |
| **FR-9** | `M` | **Pose estimation** via `solvePnPRansac` + RANSAC, **initialised on protected set** `{Road, Building, Pole}` only. Expose `R, t, pose_4x4`. | On 10-frame clip: protected-init succeeds; inliers `>30`; outputs KITTI 12-val format. | `T, E` | `stereo_vo/pose_estimation.py` |

#### Semantic Segmentation & Dynamic Mask (`FR-10..FR-13`)

| ID | Pri | Requirement | Acceptance Criterion | Verify | Module |
|---|---|---|---|---|---|
| **FR-10** | `M` | **Segmentation**: load pretrained **YOLOv8-Seg** (primary) or **Fast-SCNN**, output per-pixel `{label H×W uint8, confidence c∈[0,1]}` for 19 Cityscapes classes. | `000000.png` → `H×W` uint8 + `H×W` float32 confidence covering dynamic & static classes. | `T, D` | `semantic/segmentation.py` |
| **FR-11** | `M` | **Dynamic mask + confidence**: `M(x,y)=1` iff class ∈ `D`, `C(x,y)=c` if dynamic else `0`; expose `P_dyn(x,y)` for saliency. | Car frame → `M` has `>5%` ones on bbox; `C` matches model score; `H×W` bool + float. | `T` | `semantic/dynamic_mask.py` |
| **FR-12** | `S` | **Offline mask cache**: precompute `{M, C}` to `data/masks/{*.png, *.npy}` to bypass per-frame inference. | `python -m semantic.segmentation --offline` → `N` masks 1:1 with `image_0`. | `D` | `semantic/segmentation.py` |
| **FR-13** | `M` | **Confidence-based frame skip**: if `mean(C[M==1]) < τ_conf` or `t_seg` exceeds budget, skip semantics for that frame and fall back to geometric-only VO. | Low-confidence frame: VO still outputs pose, logs `semantic_skipped=True`. | `T` | `semantic/segmentation.py` |

#### Selective Semantic-Aware Stage, RANSAC & Hybrid BA (`FR-14..FR-21`)

| ID | Pri | Requirement | Acceptance Criterion | Verify | Module |
|---|---|---|---|---|---|
| **FR-14** | `M` | **Temporal Consistency Check**: compute 3-frame geometric residual `e_reproj` over `t-2..t`. If `e > τ_motion` → *Moving*, else *Static* (keep parked cars 100%). | Parked-car clip: `0%` false moving; moving-car clip: `>80%` car pixels flagged moving. | `T, E` | `semantic/temporal_filter.py` |
| **FR-15** | `M` | **Hard filtering v2**: drop keypoint iff `M(x,y)==1` **and** `temporal==Moving` (or blind `M==1` when running `M2-mask`). Configurable dilation `r`. | 100 pts (30 on parked car) → 100 kept; 30 on moving car → 70 kept; `r=2` removes neighbours. | `T` | `semantic_vo/hard_filter.py` |
| **FR-16** | `S` | **Adaptive soft-weighting in BA**: diagonal `W`, `w_i = σ(k·(c_i-0.5))` or class LUT; minimise `Σ w_i‖e_i‖²_Σ` in Stereo BA. | Preserves feature count vs hard drop; `w_i ∈ [0.3, 0.95]`; improves `ATE` on KITTI 09. | `T, E` | `semantic_vo/soft_weighting.py` |
| **FR-17** | `C` | **Motion Compensation**: per moving instance, estimate 6-DoF `T_obj` via ICP (`t-1..t`), warp `X_comp = T_obj⁻¹·X_dyn` → pseudo-static BA constraint (`Car/Truck/Bus` only; `Person` down-weighted `w=0.5`). | Moving-car seq: inliers `+20%` vs blind removal; `r_err` down `≥10–15%`. | `T, E` | `semantic_vo/motion_compensation.py` |
| **FR-18** | `C` | **Depth prior via object size**: regulariser `λ Σ ‖Depth - D_sem‖²` from semantic bbox width (`car≈1.8m, person≈1.7m`). | Occluded frame: `scale_drift` reduced vs pure stereo; `λ` ablation shows optimum. | `T, E` | `semantic_vo/depth_prior.py` |
| **FR-19** | `M` | **Pipeline ordering**: `All Features (saliency) → Semantic+Temporal Filter → Candidate Static + Compensated → Matching → Protected RANSAC → Full BA Hybrid E`. | Filtered count `<` raw before matcher; compensated term active only when `FR-17` enabled. | `T` | `semantic_vo/` + `stereo_vo/` |
| **FR-20** | `M` | **Geometric verification mandatory**: Semantic stage **never replaces** RANSAC + robust Huber/Tukey loss. | Metrics logged for hard vs soft vs compensated under identical RANSAC settings. | `T` | `stereo_vo/pose_estimation.py` |
| **FR-21** | `M` | **Hybrid BA contract**: implement `E` (§4.4) with Huber/Tukey per term and graceful fallback when `FR-17` or `FR-18` is disabled. | Gradient/Jacobian verified; `λ=0` and `--no-compensation` run cleanly. | `T` | `stereo_vo/pose_estimation.py` |

#### Trajectory, Evaluation & Orchestration (`FR-22..FR-31`)

| ID | Pri | Requirement | Acceptance Criterion | Verify | Module |
|---|---|---|---|---|---|
| **FR-22** | `M` | Accumulate relative poses → global `T_0..T_N` (`T_0 = I`); write `poses_pred.txt` in KITTI 12-float format. | Line count `== N`; `T_0 == I`. | `T` | `main.py` / `experiments/` |
| **FR-23** | `M` | Compute **ATE** with Umeyama `SE(3)` (default) / `Sim(3)` optional → `rmse, mean, median, std, max, min` [m]. | Matches `evo_ape kitti` within `±1%`. | `T` | `evaluation/ate.py` |
| **FR-24** | `M` | Compute **RPE** (`t_err [%]`, `r_err [deg/100m]`) over KITTI segments `100..800m`. | Matches KITTI devkit convention on unaligned camera trajectory. | `T` | `evaluation/rpe.py` |
| **FR-25** | `M` | Compute **per-frame runtime breakdown** `t_feat, t_seg, t_match, t_tri, t_pose, t_ba, t_total` (`mean, median, p95, std, FPS`); online vs. offline. | Logged in `metrics.json` and `per_frame.csv`. | `E` | `evaluation/` + `main.py` |
| **FR-26** | `S` | Compute **auxiliary diagnostics**: `n_raw, n_after_semantic, n_stereo_matches, n_temporal_matches, n_inliers, inlier_ratio, inlier_gain, mask_ratio, moving_ratio, parked_kept, hessian_cond, scale_drift, skip_ratio, failure_rate`. | No NaN; exposed in `evaluation/diagnostics.py`. | `I, T` | `evaluation/diagnostics.py` |
| **FR-27** | `S` | **Visualisation**: generate `trajectory.png` (2D BEV), `error_curve.png`, `tradeoff.png` (ATE vs runtime Pareto), `hessian.png`, and debug overlays. | Plots saved in `experiments/<run_id>/`. | `D` | `evaluation/trajectory_visualization.py` |
| **FR-28** | `M` | Provide **5 core YAML configs**: `baseline.yaml` (`M1`), `hard_temporal.yaml` (`M2`), `mask_only.yaml` (`M2-mask`), `soft_weight.yaml` (`M2b`), `motion_comp.yaml` (`M3`) + ablation YAMLs. | All 5 core YAML files exist and parse cleanly. | `I, T` | `configs/*.yaml` |
| **FR-29** | `M` | Validate **YAML config schema**: `feature`, `saliency`, `matcher`, `triangulation`, `ransac`, `semantic`, `soft_weight`, `motion_comp`, `depth_prior`, `evaluation`. | Schema validated on load (`main.py`). | `T` | `configs/*.yaml`, `main.py` |
| **FR-30** | `M` | Single canonical CLI entry `main.py` supporting `--config`, `--seq`, `--out`, `--frames`, `--offline-masks`, `--no-compensation`, `--dry-run`. | Runs without hard-coded paths (`IR-1`). | `D` | `main.py` |
| **FR-31** | `S` | Log full **reproducibility metadata** (`git_commit, config_sha256, seeds, hardware, package_versions, timings`) into `metrics.json` and `run.log`. | All required keys present in output JSON. | `I` | `experiments/` |

### 5.2 Non-Functional Requirements (`NFR-1..NFR-7`)

| ID | Requirement | Target / Verification |
|---|---|---|
| **NFR-1** | **Reproducibility** | Same config + fixed seeds (`PYTHONHASHSEED, numpy, torch, cv2, open3d`) → `ATE` within `±1%` (`T`). |
| **NFR-2** | **Performance Observability** | Per-stage timings + `hessian_cond` logged; online GPU segmentation budget **`t_seg ≤ 40 ms/frame`** or offline mask fallback (`E`). |
| **NFR-3** | **Modularity** | `stereo_vo`, `semantic`, `semantic_vo`, `evaluation` import without circular dependencies; disabled hooks are clean no-ops (`T`). |
| **NFR-4** | **Config-Driven** | Zero hard-coded magic thresholds in module code; all parameters read from YAML config (`I`). |
| **NFR-5** | **Documentation & Docstrings** | Every public function includes `Args/Returns` docstrings; `∂e/∂v_obj` Jacobian block documented when `FR-17` is enabled (`I`). |
| **NFR-6** | **Version Control Hygiene** | Conventional commits, feature branches (`feat/`, `fix/`, `docs/`), PR workflow per [`TASK.md §4`](./TASK.md) (`I`). |
| **NFR-7** | **Robustness to Seg Errors** | Low-confidence frames skipped via `τ_conf` without crashing VO; per-class precision logged (`T`). |

### 5.3 Interface Contracts (`IR-1..IR-6`)

* **`IR-1` (CLI Contract):**
  ```powershell
  python main.py --config configs/<name>.yaml --seq data/sequences/09 --out experiments/<run_id> [--frames 0:200] [--offline-masks data/masks] [--no-compensation] [--dry-run]
  ```
* **`IR-2` (Config Schema):** Defined in `FR-29` (`feature`, `saliency`, `matcher`, `triangulation`, `ransac`, `semantic`, `soft_weight`, `motion_comp`, `depth_prior`, `evaluation`).
* **`IR-3` (Experiment Output Contract):** Every run directory `experiments/<run_id>/` must contain:
  * `config.yaml` — resolved YAML configuration (including `w_table, λ, τ_motion, τ_conf, α, β`).
  * `poses_pred.txt` — predicted camera poses (`N` lines × 12 floats, KITTI `3×4` format).
  * `metrics.json` — `{ate:{rmse,mean,median,std,max,min}, rpe:{t_err,r_err,trans_rmse,rot_mean}, diagnostics:{inlier_gain,hessian_cond,scale_drift,mask_ratio,moving_ratio,parked_kept,skip_ratio,failure_rate}, runtime:{mean_ms,median_ms,p95_ms,std_ms,fps,breakdown}, git_commit, seed, aligned_with_scale}`.
  * `per_frame.csv` — `frame, t_ms, ate_i, rpe_t_i, rpe_r_i, n_inliers, inlier_gain, mask_ratio, moving_ratio, hessian_cond, w_mean, semantic_skipped`.
  * `trajectory.png`, `error_curve.png`, `run.log`, and optional `samples/`.
* **`IR-4` (Core Module Signatures):**
  * `feature_extraction.extract(img, cfg) -> (kpts, desc, scores)`
  * `saliency.rho(P_dyn, grad, cfg) -> map`
  * `dynamic_mask.build_mask(seg, conf, cfg) -> (M, C, P_dyn)`
  * `temporal_filter.filter_dynamic(M, residuals, cfg) -> is_moving`
  * `hard_filter.apply(kpts, M, is_moving, cfg) -> kpts_filtered`
  * `soft_weighting.weights(C, labels, is_moving, cfg) -> W`
  * `motion_compensation.estimate(pts3d_clusters_prev, pts3d_clusters_curr, cfg) -> {obj_id: T_obj}`
  * `depth_prior.regularize(depths, bboxes, cfg) -> depths_reg`
  * `pose_estimation.estimate(pts3d, pts2d, K, W, cfg) -> (R, t, inliers)`
* **`IR-5` (Root Entry):** `main.py` at repo root is the canonical entry point.
* **`IR-6` (Baseline Runner):** `scripts/run_baselines.sh --mask-only` invokes `configs/mask_only.yaml` to replay blind dynamic removal (`DS-SLAM` / `DynaSLAM` style).

---

## 6. Evaluation Plan & Experimental Protocol

### 6.1 Methods Under Test (`MUT`)

All methods share **identical** non-semantic configurations (`feature`, `matcher`, `triangulation`, `RANSAC`) so deltas isolate the semantic stage:

| ID | Method Name | Config File | Semantic Seg | Temporal Check | Weight / Compensation | Protected RANSAC | Answers |
|---|---|---|---|---|---|---|---|
| **M1** | **Geometric Baseline** | `configs/baseline.yaml` | Off | Off | None (Huber only) | On (`{Road,Building,Pole}`) | Lower bound reference |
| **M2-mask** | **Mask-Only (`DS-SLAM` / `DynaSLAM` replay)** | `configs/mask_only.yaml` | YOLOv8/Fast-SCNN | **Off** | **Blind `M==1 → delete`** | On | Contrast: removal loses 40–50% pts |
| **M2** | **Temporal-Aware Hard (Selective)** | `configs/hard_temporal.yaml` | YOLOv8/Fast-SCNN | 3-frame `e > τ_motion` | Selective drop (keeps parked cars) | On | `RQ1, RQ2` |
| **M2b** | **Adaptive Soft-Weighting** | `configs/soft_weight.yaml` | Same + `c(x,y)` | 3-frame `e > τ_motion` | Diagonal `W` (`Σ w_i‖e_i‖²`) | On | `RQ3, RQ5` |
| **M3** | **Full Hybrid (Soft + ICP + Saliency + Depth Prior)** | `configs/motion_comp.yaml` | Same + `c(x,y)` | 3-frame `e > τ_motion` | `W` + `T_obj` ICP warp + `ρ` + `λ` prior | On | `RQ4, RQ6, RQ7` |

### 6.2 Sequence Selection Strategy (Pre-Registered)

* **Primary High-Dynamic Sequences:** **KITTI `09` and `10`** (most moving cars where systematic outliers dominate; largest expected gap between `M3/M2b` and `M2-mask`).
* **Low/Medium-Dynamic Control:** **KITTI `00` or `02`** (verifies semantics does not degrade trajectory when dynamic objects are scarce).
* **Full Benchmark Generalisation:** **KITTI `00–10`** for aggregate `t_err / r_err` curves and Pareto analysis.

### 6.3 Evaluation Metrics & Alignment Conventions

1. **Absolute Trajectory Error (`ATE`, `evaluation/ate.py`):**
   * Global consistency after optimal Umeyama `SE(3)` alignment (default; if `Sim(3)` scale alignment is used, log `aligned_with_scale: true`).
   * `ATE_rmse = sqrt((1/N) Σ ‖p_i - q_i‖²)` [m], plus `mean, median, std, max, min`. Must match `evo_ape kitti` within `±1%`.
2. **Relative Pose Error (`RPE`, `evaluation/rpe.py`):**
   * Evaluated on **unaligned** trajectories in KITTI camera frame (`cam0`, both GT and pred zeroed at `T_0 = I`).
   * For relative motion error `E_i = (P_i⁻¹ P_{i+Δ})⁻¹ (Q_i⁻¹ Q_{i+Δ})` over segment lengths `Δ ∈ {100, 200, ..., 800} m`:
     * `t_err [%]`: translational drift percentage over segment length.
     * `r_err [deg/100m]`: rotational drift in degrees per 100 meters (**split explicitly** — motion compensation improves `r_err` most by preserving diverse rays).
3. **Runtime & Latency (`FR-25`):**
   * Per-frame wall-clock breakdown: `t_feat, t_seg, t_match, t_tri, t_pose, t_ba, t_total` (`mean, median, p95, std` in `ms`, `FPS = 1000 / mean_ms`), reported for both **online GPU** and **offline cached-mask** modes.
4. **Auxiliary Diagnostics (`evaluation/diagnostics.py`, `FR-26`):**
   * `inlier_gain = n_inliers(M3) - n_inliers(M2-mask)`
   * `mask_ratio = (#M==1)/(H·W)`, `moving_ratio = (#M_moving==1)/(H·W)`, `parked_kept = (#M_static_kept)/(H·W)`
   * `hessian_cond = cond(H)` and `hessian_rank` (conditioning of the pose normal matrix `Jᵀ W J`)
   * `scale_drift = |‖t‖_pred - ‖t‖_gt| / ‖t‖_gt` per 100 m
   * `skip_ratio` (fraction of frames with `semantic_skipped=True`) and `failure_rate` (`n_inliers < 20`).

### 6.4 Experimental Protocol & Repetition

1. Load YAML config, fix RNG seeds (`PYTHONHASHSEED, numpy, torch, cv2, open3d`), and log `w_table, λ, τ_motion, τ_conf, α, β`.
2. Run VO across frames `0..N-1` → write `poses_pred.txt` and `per_frame.csv` (applying `τ_conf` frame-skip guard if needed).
3. Compute aligned `ATE` (`SE(3)`), unaligned `RPE` (`t_err, r_err`), `inlier_gain`, `hessian_cond`, `scale_drift`, and runtime statistics → write `metrics.json` and plots.
4. For stochastic stages (RANSAC / ICP), run **3 deterministic seeds** per `(method, sequence)` and report `mean ± std`. Never tune hyperparameters post-hoc on test sequences (exploratory runs go to `experiments/exploratory/`).

### 6.5 Expected Result Table Templates

**Table 1 — Primary Comparison on High-Dynamic Sequences (KITTI `09` & `10`)**

| Method | Type | `ATE_rmse` ↓ (m) | `t_err` ↓ (%) | `r_err` ↓ (deg/100m) | `inlier_gain` ↑ (vs `M2-mask`) | `hessian_cond` ↓ | Runtime ↓ (ms) | `FPS` ↑ |
|---|---|---|---|---|---|---|---|---|
| **M1 Baseline** | Geometric-only | TBD | TBD | TBD | — | TBD | TBD | TBD |
| **M2-mask (`Dyna` replay)** | Blind hard delete | TBD | TBD | TBD | `0` (reference) | TBD | TBD | TBD |
| **M2 Temporal Hard** | Selective hard | TBD | TBD | TBD | `+TBD%` (parked kept) | TBD | TBD | TBD |
| **M2b Soft-Weighting** | Adaptive `W` | TBD | TBD | TBD | `+TBD%` | TBD | TBD | TBD |
| **M3 Full Compensated** | Soft + ICP + `ρ` + `λ` | **TBD** | **TBD** | **TBD (target ≥15%↓)** | **Target ≥+20%** | **↓ Best** | TBD | TBD |

**Table 2 — Full Benchmark Summary (`KITTI 00–10`)**
* Report per-sequence and paired deltas (`Δ vs M1` and `Δ vs M2-mask`) across `00–10` (`mean ± std` over 3 seeds). Target ranking on `09–10`: **`M3 > M2b > M2 > M2-mask > M1`**.

### 6.6 Mandatory Ablation Matrix (`A1–A8`)

| ID | Factor Varied | Settings Swept | Answers | Priority |
|---|---|---|---|---|
| **A1** | Dynamic & protected class set | `D = {car}` vs `{car,person}` vs full 6-class + protected `{road,building,pole}` | `RQ2` | `M` |
| **A2** | Mask dilation radius | `r = 0, 1, 2` px | Over-filtering vs boundary bleed | `M` |
| **A3** | Motion & confidence thresholds | `τ_motion = 1.5, 3.0, 5.0` px; `τ_conf = 0.2, 0.5` | `RQ2, RQ5` (skip trade-off) | `M` |
| **A4** | Soft-weighting parameters | `α (k) = 0.5, 0.8, 1.0`; `w_moving_car = 0.2, 0.3, 0.5` | `RQ3, RQ5` | `S` |
| **A5** | Feature detector & budget | `SuperPoint` vs `ORB`; `nfeatures = 1000, 2000, 4000` | `RQ5` (Pareto frontier) | `S` |
| **A6** | Semantic saliency weights | `(α, β) = (1.0, 0.0)` vs `(0.7, 0.3)` vs `(0.5, 0.5)` in `ρ(x,y)` | `RQ6` (`hessian_cond`) | `S` |
| **A7** | Object-size depth prior weight | `λ = 0, 0.01, 0.1, 1.0` | `RQ7` (`scale_drift`) | `S` |
| **A8** | Motion compensation (ICP) | `M3` vs `M3-no-ICP` (`--no-compensation`) + `icp_iters = 5, 10, 20` | `RQ4` (`inlier_gain`, `r_err`) | `C` |

### 6.7 Required Visualisation Artifacts (`FR-27`)

| Output File | Description | Source Module / Script |
|---|---|---|
| `trajectory.png` / `.html` | 2D BEV trajectory overlay (`GT` vs `M1` vs `M2-mask` vs `M2` vs `M2b` vs `M3`) | `evaluation/trajectory_visualization.py` |
| `error_curve.png` & `diagnostics_curve.png` | Per-frame `ate_i, rpe_i, mask_ratio, moving_ratio, hessian_cond, semantic_skipped` | `evaluation/trajectory_visualization.py` |
| `tradeoff.png` & `hessian.png` | Pareto plot (`ATE_rmse` vs `t_total` ms) and `r_err` vs `hessian_cond` scatter | `scripts/plot_pareto.py` |
| `samples/mask_*.png` & `saliency_*.png` | Qualitative overlays: `M` vs `M_moving` vs `M_static_kept` (parked cars) and `ρ(x,y)` heatmap | `semantic/dynamic_mask.py`, `stereo_vo/saliency.py` |
| `samples/warp_*.ply` | 3D point cloud before/after per-object ICP warp | `semantic_vo/motion_compensation.py` |

### 6.8 Pass / Fail Acceptance Gates (`G1–G5`) & Success Levels

| Gate | Level | Pass Condition |
|---|---|---|
| **G1 — Runs** | **Minimum** | `M1` and selective `M2` run end-to-end on a KITTI sequence (`data/sequences/09` or `10`) producing valid `poses_pred.txt` without crash, with parked-car points retained. |
| **G2 — Metrics** | **Minimum** | `evaluation/{ate,rpe,diagnostics}.py` execute without NaN, match `evo_ape` within `±1%`, and log `hessian_cond`. |
| **G3 — Comparison** | **Target** | Table 1 (§6.5) completed on **KITTI `09` or `10`** plus a control sequence (`00/02`), comparing `M1`, `M2-mask` (`DS-SLAM`/`DynaSLAM`), `M2`, and `M2b`, with `tradeoff.png` Pareto plot. |
| **G4 — Analysis** | **Target / Stretch** | `≥1` mandatory ablation (`A1/A2/A3`) plus saliency (`A6`) or depth prior (`A7`) slice and qualitative failure/mask overlays completed. |
| **G5 — Breakthrough** | **Stretch** | `M3` (or `M2b`) demonstrates `inlier_gain > 20%` and `r_err` reduction `≥ 15%` (or improved `hessian_cond`) over blind mask removal (`M2-mask`) across 3 seeds (`mean ± std`). |

---

## 7. Risk Register & Mitigations

| Risk | Impact | Mitigation Strategy |
|---|---|---|
| **GPU segmentation latency (`t_seg > 40 ms`)** | Drops online FPS | Use lightweight YOLOv8n/m-Seg or Fast-SCNN; provide offline mask cache (`FR-12`, `data/masks/`); apply `τ_conf` frame skip (`FR-13`). |
| **Over-filtering (40–50% feature loss if blind)** | Under-constrained pose / tracking failure | Use 3-frame temporal check (`FR-14`) + soft-weighting (`FR-16`) + saliency sampler (`FR-5`); never blind-delete `Car` in `M2/M2b/M3`. |
| **Segmentation false positives (e.g., sky → building)** | Wrong BA weights or corrupted ICP cluster | Gate with `τ_conf` skip (`FR-13`) and class-agnostic reprojection residual check (`FR-20`); log per-class precision (`NFR-7`). |
| **ICP drift on non-rigid objects (pedestrians)** | Inaccurate `T_obj` corrupts BA | Restrict ICP compensation (`FR-17`) strictly to rigid classes (`Car, Truck, Bus`); down-weight pedestrians (`w = 0.5`) without warping. |
| **Stereo scale drift under occlusion** | Global `ATE` drift | Apply object-size depth prior regulariser `λ‖Depth - D_sem‖²` (`FR-18`, `A7`). |
| **Data / alignment mismatch in evaluation** | Invalid `ATE` / `RPE` numbers | Assert `len(image_0) == len(image_1) == len(poses) == len(times)` before run; report both `SE(3)`-aligned `ATE` and unaligned `RPE` + `scale_drift`. |

---

## 8. Stakeholders & References

* **Author:** Nguyen Lam Tan · **Advisor:** TS. Nguyen Thanh Tuan
* **Primary References:**
  * Project Proposal: `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` (repo root).
  * Theoretical Foundations: [`docs/THEORY_NOTE.md`](./THEORY_NOTE.md) (Hartley & Zisserman 2003; Triggs et al. 2000; Nistér 2004).
  * Benchmarks & Metrics: Geiger et al., *KITTI Vision Benchmark Suite* (CVPR 2012); Sturm et al., *RGB-D SLAM Benchmark* (IROS 2012).
  * Dynamic SLAM Baselines: Yu et al., *DS-SLAM* (IROS 2018); Bescós et al., *DynaSLAM* (RA-L 2018).
