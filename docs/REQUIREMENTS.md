# Requirements — Semantic-Aware Robust Stereo Visual Odometry

> **Parent:** [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) · **Companion:** [`EVALUATION_PLAN.md`](./EVALUATION_PLAN.md)  
> **Source:** `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` §2-§5 + `PROJECT_DEFINITION.md §5-§6` (v0.2.0 expert: selective compensation + adaptive weighting)  
> **Date:** 2026-08-27 · **Version:** 0.2.0 · **Status:** Draft (improved)

This document makes the proposal testable: each requirement has an ID, acceptance criterion, and a verification method tied to a file in the repo.

---

## 1. Conventions

* **ID scheme:** `FR-n` functional, `NFR-n` non-functional, `DR-n` data, `IR-n` interface, `CR-n` constraint.
* **Priority:** `M` must (minimum), `S` should (target), `C` could (stretch) — aligns with `PROJECT_DEFINITION.md §9` (Minimum/Target/Stretch).
* **Verification:** `I` inspection, `D` demonstration, `T` test (unit/integration), `E` evaluation run.
* Change vs v0.1.0: FR-9..FR-14 expanded per expert 5 directions (§6.3). Old hard-only `FR-12` becomes `FR-12` + `FR-13` (temporal), IDs preserved where possible, new FR-14..FR-20 added.

---

## 2. Functional Requirements

### 2.1 Data Ingestion & Calibration

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-1 | M | Load rectified stereo sequence from `data/image_0/*.png` + `data/image_1/*.png` in timestamp order (`times.txt`). | 1201-pair `data/` loads without drop; ordering matches `times.txt` | T, D | `configs/` + data loader (to be placed in `stereo_vo/` or `experiments/`) |
| FR-2 | M | Parse `data/calib.txt` (`P0..P3` 3×4) and expose `K`, `f`, `cx`, `cy`, baseline `B`. | `P0[0,0]==f`, `B = -P1[0,3]/f` (KITTI) within `1e-6`; `P2/P3` stereo pair consistent | T | calibration loader |
| FR-3 | M | Parse ground truth `data/poses.txt` (N lines, 12 floats = `3×4` `[R\|t]`) into `SE(3)` `4×4` trajectories. | `poses.txt` 1201×12 → 1201 `4×4`; first pose is identity | T | `evaluation/` helpers |

### 2.2 Stereo VO Baseline (`stereo_vo/`) — now with saliency & protected init

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-4 | M | **Feature extraction** with configurable detector: `SuperPoint` (primary, expert) or `ORB`/`SIFT` fallback. Params (`nfeatures`, `scaleFactor`, `nlevels`, `nms_radius`) in `configs/`. | On KITTI frame: SuperPoint or ORB nfeatures=2000 → `≥500` kpts, descriptors correct dim; config switch changes output | T, E | `stereo_vo/feature_extraction.py` |
| FR-5 | M | **Semantic saliency sampling** `ρ(x,y)=α·(1-P_dyn(x,y)) + β·‖∇I(x,y)‖` to enforce uniform coverage on `Road/Building/Pole` and suppress dense car clusters; mitigates Hessian degeneracy (expert #4). | Highway frame: feature spatial variance on `Road` > naive baseline by ≥30% ; `α,β` in config | T | `stereo_vo/saliency.py` (new) |
| FR-6 | M | **Stereo matching** left↔right with epipolar/disparity check; masked/saliency-aware (excludes high `P_dyn` without extra step). Matcher `BFMatcher`/`FLANN` + ratio 0.75 + optional L-R consistency. | ≥60% of retained keypoints get stereo match `d>0`; `data/calib.txt` focal/baseline used | T | `stereo_vo/stereo_matching.py` |
| FR-7 | M | **Triangulation / depth**: recover 3D via `Z = f·B/d`, `X=(u-cx)Z/f`, `Y=(v-cy)Z/f` or `cv2.triangulatePoints` using `P0,P1`. Reject `Z≤0`, `Z>80m`, `d<1px`. Include hook for depth prior (FR-18). | For `d=10,f=707,B≈0.54→Z≈38m` within 1%; rejects invalid | T | `stereo_vo/triangulation.py` |
| FR-8 | M | **Temporal matching** left(t)↔left(t+1) (or left-right filtered set) with descriptor + ratio + averaging `P_dyn` gate (skip features whose 2-frame optical-flow-averaged mask velocity is high — expert pipeline). | Tracks span ≥2 frames; ≥100 3D-2D correspondences/pair on KITTI city | T | `stereo_vo/temporal_matching.py` |
| FR-9 | M | **Pose estimation** via `solvePnPRansac` (or stereo PnP) + RANSAC, **initialised on protected set** `{Road, Building, Pole}` only (expert 5-point RANSAC). Must expose `R,t,pose_4x4`. | On 10-frame clip: protected-init succeeds; inliers `>30`; `poses_pred.txt` KITTI 12-val | T, E | `stereo_vo/pose_estimation.py` |

### 2.3 Semantic Segmentation & Dynamic Mask (`semantic/`) — real-time + confidence

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-10 | M | **Segmentation** `semantic/segmentation.py`: load pretrained **YOLOv8-Seg** (primary) or **Fast-SCNN** (light), output per-pixel `{label `H×W` uint8, confidence `c∈[0,1]`} for 19 Cityscapes classes. No from-scratch training. | `data/image_0/000000.png` → `H×W` uint8 + `H×W` float32 confidence; covers `person,car,truck,bus,motorcycle,bicycle,road,building,pole,...` | T, D | `semantic/segmentation.py` |
| FR-11 | M | **Dynamic mask + confidence** `semantic/dynamic_mask.py`: `M(x,y)=1` iff class ∈ `D = {person, car, truck, bus, motorcycle, bicycle}` (configurable), plus `C(x,y)=c` if dynamic else `0`; expose `P_dyn(x,y)` for saliency. | Car frame → `M` >5% ones on bbox; `C` matches model score; `H×W` bool + float | T | `semantic/dynamic_mask.py` |
| FR-12 | S | **Offline mask cache**: precompute `{M,C}` to `data/masks/{*.png, *.npy}` to avoid per-frame inference. | `python -m semantic.segmentation --offline` → 1201 masks 1:1 with `image_0` | D | `semantic/segmentation.py` |
| FR-13 | M | **Confidence-based frame skip** (expert latency fix): if `mean(C[M==1]) < τ_conf` or model latency > budget, skip semantic for that frame and fall back to geometric-only, never crash VO. | Low-confidence frame: VO still produces pose, log `semantic_skipped=True` | T | `semantic/segmentation.py` |

### 2.4 Selective Semantic-Aware Stage (`semantic_vo/`) — expert 5 directions

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-14 | M | **Temporal Consistency Check** `semantic/temporal_filter.py` (expert #1, easy): for each pixel in `M`, compute **3-frame geometric residual** `e_reproj` over `t-2..t` (not `t-1..t` to avoid velocity coupling). If `e > τ_motion` → *Moving*, else *Static* (parked car → static, keep 100% of its points). | Synthetic parked-car clip: 0 false dynamic; moving-car clip: >80% of car pixels flagged moving; threshold in config | T, E | `semantic/temporal_filter.py` (new) |
| FR-15 | M | **Hard filtering v2** `semantic_vo/hard_filter.py`: drop keypoint only if `M(x,y)==1` **and** `temporal=Moving` (selective, not blind). Dilation `r` default 1, class-specific. | 100 pts, 30 on parked car (static) → 100 kept; 30 on moving car → 70 kept; `r=2` neighbours removed | T | `semantic_vo/hard_filter.py` |
| FR-16 | S | **Soft / adaptive weighting in BA** `semantic_vo/soft_weighting.py` (expert #2, now Target): build diagonal `W`, `w_i = σ(k·(c_i-0.5))` or class table `w_road=0.95, w_building=0.95, w_moving_car=0.3, w_ped=0.5, w_parked_car=0.90`; minimise `Σ w_i‖e_i‖²_Σ` in Stereo BA (not binary `0/1`). | Weighted BA preserves count vs hard; ATE on KITTI 09 within 1% of expected table; `w_i∈[0.3,0.95]` | T, E | `semantic_vo/soft_weighting.py` |
| FR-17 | C | **Motion Compensation** `semantic_vo/motion_compensation.py` (expert #3 breakthrough, hard): per dynamic *instance* (connected `M` component), estimate **6-DoF `T_obj`** via **ICP** on its 3D points between `t-1..t`; warp `X_comp = T_obj⁻¹·X_dyn` → **pseudo-static** constraint `Σ_comp w_sem‖e_reproj‖²` in hybrid BA. Rigid bodies only (`Car/Truck/Bus`); pedestrians down-weighted not warped. | Moving-car sequence: inliers +20% vs hard removal; `r_err` down ≥10% ; non-rigid ped: no ICP, `w=0.5` | T, E | `semantic_vo/motion_compensation.py` (new) |
| FR-18 | C | **Depth prior via object size** `semantic_vo/depth_prior.py` (expert #5): regulariser `λ Σ ‖Depth - D_semantic‖²` where `D_semantic` from bbox width (car≈1.8m, person≈1.7m) in disparity optimisation; `λ` in config. | Occluded frame: scale drift reduced vs pure stereo; `λ` ablation shows optimum | T, E | `semantic_vo/depth_prior.py` (new) |
| FR-19 | M | **Ordering & residual gate:** pipeline is `All Features (saliency-sampled) → Semantic+Temporal Filter → Candidate Static + Compensated → Matching → RANSAC (protected) → Full BA hybrid E` per `PROJECT_DEFINITION.md:120` §6.4. | Filtered count < raw before matcher; compensated term appears only if FR-17 enabled | T | `semantic_vo/` + `stereo_vo/` integration |

### 2.5 Geometric Verification (still mandatory)

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-20 | M | Semantic stage **never replaces** RANSAC. Even with `M==0`, RANSAC + robust Huber/Tukey still runs; hybrid BA `E` always includes robust loss. | Metrics logged for hard vs soft vs compensated under same RANSAC | T | `stereo_vo/pose_estimation.py` |

### 2.6 Hybrid Bundle Adjustment Objective (design contract)

| ID | Requirement |
|---|---|
| FR-21 | Implement hybrid `E = Σ_static ‖e‖²_Σ + Σ_compensated w_sem‖e‖²_Σ + λ Σ ‖Depth - D_sem‖²` with Huber/Tukey per term, per `PROJECT_DEFINITION.md:122` §6.4. If FR-17 disabled, second term vanishes; if FR-18 disabled, third term vanishes — still valid weighted BA. Verify gradient/Jacobian path for `w_sem` and optional object-velocity block `∂e/∂v_obj`. |

### 2.7 Trajectory & Evaluation (`evaluation/`)

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-22 | M | Accumulate relative poses → global `T_0..T_N`, `T_0 = I`; write `poses_pred.txt` KITTI 12-val. | line count ==1201; `T0==I` | T | `main.py`/`experiments/` |
| FR-23 | M | Compute **ATE** with Umeyama `SE(3)` (default) / `Sim(3)` optional → `rmse,mean,median,std,max,min` [m]; match `evo_ape` ±1%. | `evaluation/ate.py` | T | `evaluation/ate.py` |
| FR-24 | M | Compute **RPE** `t_err [% or m]` / `r_err [deg/100m]` per KITTI segments 100..800m. | `evaluation/rpe.py` | T | `evaluation/rpe.py` |
| FR-25 | M | Compute **runtime per frame** breakdown `t_feat, t_seg, t_match, t_tri, t_pose, t_total` → `mean, median, p95, std, FPS`; report offline vs online. | logger | E | `evaluation/` + `experiments/` logger |
| FR-26 | S | Diagnostics beyond ATE: `n_raw, n_after_semantic, n_stereo_matches, n_temporal_matches, n_inliers, inlier_ratio, mask_ratio, failure_rate, hessian_cond, inlier_gain_vs_hard, r_err_split` per `EVALUATION_PLAN.md:133` | `diagnostics.py` | I | `evaluation/diagnostics.py` (new) |
| FR-27 | S | Visualisation `evaluation/trajectory_visualization.py` → `trajectory.png` + `error_curve.png` + `tradeoff.png` (ATE vs runtime Pareto). | script exists | D | `evaluation/trajectory_visualization.py` (to add) |

### 2.8 Experiment Orchestration (`configs/` + `experiments/` + `main.py`)

| ID | Pri | Requirement | Acceptance | Verify | Module |
|---|---|---|---|---|---|
| FR-28 | M | YAML configs: `configs/baseline.yaml` (M1), `configs/hard_mask.yaml` (M2 temporal-aware hard), `configs/soft_weight.yaml` (M2b), `configs/motion_comp.yaml` (M3) + per-ablation YAMLs. | 4 YAMLs exist | I | `configs/` |
| FR-29 | M | Config schema extends v0.1 IR-2 with `feature:{type:(superpoint|orb|sift), nfeatures, scaleFactor, nlevels}`, `saliency:{alpha,beta}`, `matcher:{type,ratio}`, `triangulation:{max_depth,min_disparity}`, `ransac:{iters,reproj_thresh,confidence,protected_classes}`, `semantic:{model:(yolov8-seg|fast-scnn), classes, threshold, dilation, tau_conf, tau_motion}`, `soft_weight:{alpha, table}`, `motion_comp:{enabled, icp_iters}`, `depth_prior:{lambda}`, `evaluation:{align}` | schema validated | T | `configs/*.yaml` |
| FR-30 | M | Single entry `python main.py --config configs/<name>.yaml --seq data [--frames 0:200] [--offline-masks data/masks]` | loads YAML, no hard-coded paths | D | `main.py` |
| FR-31 | S | Reproducibility log: `git_commit, config, seeds, hardware, timings` in `metrics.json`. | keys present | I | `experiments/` |

---

## 3. Non-Functional Requirements

| ID | Requirement | Target | Verify |
|---|---|---|---|
| NFR-1 | **Reproducibility** — same config+seed → ATE within 1%. | deterministic | T |
| NFR-2 | **Performance observability** — per-stage timings + `t_seg` + `hessian_cond` logged; **latency budget `t_seg ≤ 40 ms`** on GPU or offline fallback documented. | mean/p95 + budget | E |
| NFR-3 | **Modularity** — `stereo_vo`, `semantic`, `semantic_vo`, `evaluation` importable without cycle; baseline runs with `semantic` off; motion-comp depth-prior hooks are no-ops when disabled. | import smoke | T |
| NFR-4 | **Config-driven** — no hard-coded thresholds (nfeatures, ratio, RANSAC, `τ_motion`, `τ_conf`, `α,β, w_table, λ, icp_iters`). | grep config-only | I |
| NFR-5 | **Documentation** — `docs/` renders; every public function has docstring `Args/Returns`; Jacobian `∂e/∂v_obj` documented when FR-17 enabled. | pydocstyle | I |
| NFR-6 | **Version control hygiene** — `rules/github.md` (conventional commits, `feat/`/`fix/` branches, PRs). | git log | I |
| NFR-7 | **Robustness to segmentation error** — low-confidence frames skipped, VO never crashes; per-class precision logged (expert). | fallback test | T |

---

## 4. Tech Stack & Dependencies (`proposal §4`, updated expert)

| Layer | Choice | Locked version approach |
|---|---|---|
| Language | Python 3.10+ | `pyproject.toml` / `requirements.txt` |
| DL | PyTorch + torchvision + **Ultralytics YOLOv8-Seg** / **Fast-SCNN** | `torch>=2.0`, `ultralytics>=8`, `fast-scnn` fork or `segmentation-models-pytorch` |
| Features | **SuperPoint** (primary, `torch.hub` / `SuperGlue` repo) or ORB/SIFT fallback | `superpoint` or `kornia` |
| Vision | OpenCV (`cv2`) | `opencv-python>=4.8` |
| ICP | Open3D or `scipy.spatial.cKDTree` + SVD | `open3d>=0.17` |
| BA | `scipy.optimize.least_squares` (LM) or `g2o`/`Ceres` binding for weighted BA | `scipy` |
| Numerics | NumPy, SciPy | `numpy`, `scipy` |
| Matching | BFMatcher / FLANN (OpenCV) + SuperGlue optional | — |
| Pose | `cv2.solvePnPRansac` / 5-point (`cv2.findEssentialMat`) | — |
| Viz | Matplotlib; Open3D optional | `matplotlib`, `open3d` |
| Data | KITTI Odometry 00-10 (`data/` = 1 seq + symlinks) | local `data/` |
| Config | YAML (`PyYAML`) | `pyyaml` |
| Quality | ruff / flake, pytest | dev deps |

> `requirements.txt` still to be created — include `ultralytics` if choosing YOLOv8-Seg.

---

## 5. Data Requirements

| ID | Requirement |
|---|---|
| DR-1 | Dataset: **KITTI Odometry 00-10** stereo with `P0..P3` in `calib.txt`, `poses.txt`, `times.txt`. Local `data/` satisfies one seq (1201). Additional seq **09-10** (most dynamic, expert focus) symlinked to `datasets/kitti_09` etc. |
| DR-2 | Image format: `*.png` `~1241×376` rectified. |
| DR-3 | Calibration: `P0..P3` 3×4; `f = P0[0,0]`, `cx = P0[0,2]`, `cy = P0[1,2]`, `B = (P0[0,3]-P1[0,3])/f`. Handle `0`-baseline `P0`. |
| DR-4 | GT poses: `N` lines 12 floats row-major `3×4` → `4×4` append `[0,0,0,1]`; first pose origin. |
| DR-5 | Ignore: `data/`, `datasets/`, `data/masks/`, `checkpoints/` gitignored (`.gitignore:6`). |
| DR-6 | Classes: dynamic `D = {person, car, truck, bus, motorcycle, bicycle}` + static protected `{road, building, pole}` (expert 5-point init), configurable. |
| DR-7 | If KITTI download is incomplete, repo must still run on bundled `data/` alone (graceful). |

---

## 6. Interface Requirements

| ID | Interface | Spec |
|---|---|---|
| IR-1 | **CLI** | `python main.py --config configs/<name>.yaml --seq data [--frames 0:200] [--offline-masks data/masks] [--no-compensation]` |
| IR-2 | **Config schema** | See FR-29 for full keys; example `semantic.model: yolov8n-seg/fast-scnn`, `temporal.tau_motion`, `soft_weight.table`, `motion_comp.enabled`, `depth_prior.lambda` |
| IR-3 | **Output contract** | `experiments/<run_id>/` contains `poses_pred.txt` (KITTI), `metrics.json` (`{ate:{rmse,mean}, rpe:{t_err,r_err}, diagnostics:{inlier_gain,hessian_cond}, runtime:{mean_ms,fps,breakdown}}`), `config.yaml` (resolved), `trajectory.png`, `per_frame.csv` |
| IR-4 | **Module API (illustrative)** | `extract(img,cfg)->(kpts,desc,scores)` · `saliency.rho(P_dyn,grad,cfg)->map` · `build_mask(seg,conf,cfg)->(M,C,P_dyn)` · `temporal_filter(M, residuals,cfg)->is_moving` · `hard_filter.apply(kpts,M,is_moving,cfg)->kpts_f` · `soft_weighting.weights(C,cfg)->W` · `motion_compensation.estimate(pts3d_clusters,cfg)->{T_obj}` · `pose_estimation.estimate(pts3d,pts2d,K,W,cfg)->(R,t,inliers)` · `depth_prior.regularize(depths,bboxes,cfg)->depths_reg` |
| IR-5 | **Root entry** | `main.py` canonical; shim at `experiments/main.py` if needed; empty `main` file removed. |
| IR-6 | **Baselines** | `scripts/run_baselines.sh` can invoke mask-only mode emulating **DS-SLAM / DynaSLAM** for fair comparison vs compensation (expert). |

---

## 7. Constraints

| ID | Constraint |
|---|---|
| CR-1 | No full SLAM loop-closure / global map in v1 (BA is local/windowed only). |
| CR-2 | No training segmentation from scratch — pretrained only (fine-tune optional stretch). |
| CR-3 | No LiDAR/IMU fusion in base scope. |
| CR-4 | Single machine CPU+optional CUDA; CUDA auto-detected; offline mask mode must work CPU-only. |
| CR-5 | Git hygiene per `rules/github.md:5-126`. |
| CR-6 | Keep global `E` backward-compatible: disabling `motion_comp` / `depth_prior` still yields valid weighted BA (FR-21). |

---

## 8. Traceability Matrix

| Requirement | File(s) | Planned test |
|---|---|---|
| FR-1..FR-3 | data loader + `evaluation/` helpers | `tests/test_data.py` |
| FR-4..FR-9 | `stereo_vo/*.py` (+ `saliency.py`) | `tests/test_stereo_vo.py` |
| FR-10..FR-13 | `semantic/*.py` (+ `temporal_filter.py`) | `tests/test_semantic.py` |
| FR-14..FR-19 | `semantic_vo/*.py` + `semantic/temporal_filter.py` | `tests/test_semantic_vo.py` |
| FR-20..FR-21 | `stereo_vo/pose_estimation.py` (BA) | integration test |
| FR-22..FR-27 | `evaluation/*.py` + `diagnostics.py` | `tests/test_evaluation.py` + `evo` cross-check |
| FR-28..FR-31 | `configs/`, `main.py`, `experiments/` | `tests/test_configs.py` + demo run |
| IR-6 | `scripts/run_baselines.sh` | DS-SLAM mask-only replay |

---

## 9. Acceptance for the Whole System

Accepted when **all `M` FRs** pass `T` and `python main.py --config configs/<name>.yaml --seq data` produces `poses_pred.txt + metrics.json` comparable across `M1/M2/M3` per `EVALUATION_PLAN.md §5` where `M2` is temporal-aware hard and `M3` is soft+compensation (not blind hard), with DS-SLAM mask-only logged as reference.

---

## 10. Out of Scope (Explicit Non-Goals)

* Training/fine-tuning segmentation on KITTI (stretch).
* Dense semantic mapping.
* Embedded Jetson deployment — but latency + skip logic is in scope per NFR-2 / FR-13.

---

## 11. Change Control

PR label `docs`, review; FR IDs stable (append, never reuse). v0.2.0 adds FR-14..FR-21; old FR-12/13 refined not renumbered beyond insertion.

