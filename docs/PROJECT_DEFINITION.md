# Project Definition — Semantic-Aware Robust Stereo Visual Odometry in Dynamic Environments

> **Source:** `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` (2026) — Nguyen Lam Tan / TS. Nguyen Thanh Tuan, Computer Vision track.  
> **Expert input:** DeepSeek VO/SLAM review — "systematic outliers, selective motion compensation + adaptive weighting" (2026-08-26).  
> **Date:** 2026-08-27 · **Version:** 0.2.0 · **Status:** Draft (improved)  
> **Related docs:** [`REQUIREMENTS.md`](./REQUIREMENTS.md) · [`EVALUATION_PLAN.md`](./EVALUATION_PLAN.md) · [`PROPOSAL_DELTA.md`](./PROPOSAL_DELTA.md) · [`../rules/github.md`](../rules/github.md) · [`CHECKLIST.MD`](./CHECKLIST.MD)

---

## 1. Executive Summary

**Visual Odometry (VO)** estimates camera ego-motion from consecutive images and is foundational for autonomous driving, robotics, and GPS-denied navigation. Classical Stereo VO assumes the majority of observed features belong to a static scene. In urban traffic this assumption breaks — features on cars, buses, motorcycles, bicycles, and pedestrians introduce false correspondences that bias pose estimation and cause trajectory drift, even with RANSAC.

This project builds a **Semantic-Aware Stereo Visual Odometry** system that uses **Semantic Segmentation** as a complementary cue: a pretrained model labels potentially dynamic regions, a **Dynamic Mask** marks them, and a **Semantic-Aware Feature Filtering** stage removes or down-weights those features *before* stereo/temporal matching and PnP. The system keeps geometric verification (RANSAC) and evaluates quantitatively against a pure-geometric baseline on KITTI-like stereo sequences.

**Core research stance (from proposal §10):** the project does *not* presuppose that semantics always helps. It aims to answer *whether*, *when*, and *at what computational cost* semantic filtering improves `ATE / RPE`.

**Improvement in v0.2.0 (expert review):** naive hard-masking of every `Car/Person` pixel loses 40–50% of features in dense urban scenes and discards *parked* cars that are valid static landmarks. The project now adopts **Selective Motion Compensation + Adaptive Weighting**: semantics gives *class* prior, geometry gives *motion* state (3-frame residual), and the optimizer uses per-landmark weights and optional per-object 6-DoF compensation to turn dynamic points into pseudo-static constraints instead of blindly discarding them.

---

## 2. Problem Statement and Context

### 2.1 Background

A typical Stereo VO pipeline is:

```
calibration → rectification → feature extraction → stereo matching
→ triangulation / disparity → temporal matching → pose estimation (PnP + RANSAC) → trajectory
```

Pose between frames is `T ∈ SE(3)`, `T = [[R, t],[0, 1]]`, `R ∈ SO(3)`, `t ∈ R³`. Depth from disparity: `Z = f·B / d` (focal length `f`, baseline `B`, disparity `d`).

Optimisation is non-linear Levenberg-Marquardt over reprojection errors `e_reproj` with robust loss (Huber / Tukey). This works when outliers are random and sparse.

### 2.2 Real-World Failure Mode — Systematic Outliers

```
Static-scene assumption → clustered systematic outliers (car, pedestrian = 40-50% of features)
→ robust loss "pulled" off-center → incorrect pose (especially translation) → trajectory drift
```

*Why RANSAC / Huber is not enough:* dynamic objects produce **systematic, clustered** outliers (e.g. an entire car moving coherently). They are not i.i.d. noise; a large coherent cluster can dominate the Hessian and appear geometrically consistent (e.g. car moving parallel to camera). Huber/Tukey down-weights large residuals but does not know *which* cluster is wrong.

Geometric outlier rejection alone has no notion of *object class*.

### 2.3 Proposed Direction — From Removal to Compensation

```
Stereo Images (Left + Right)
   ├─► Feature Tracking (SuperPoint or ORB, §6.1)
   │         └─► Saliency-guided sampling ρ(x,y) (§3.3-4)
   └─► Semantic Segmentation (YOLOv8-Seg / Fast-SCNN, 19 Cityscapes classes)
             └─► Dynamic Mask M(x,y)  ─►  Temporal Consistency Check (3-frame residual)
                        │                           │
                        │              ┌────────────▼────────────┐
                        │              │ Static? keep 100%       │
                        │              │ (parked car = static)   │
                        │              └────────────┬────────────┘
                        ▼                           ▼
              Adaptive Weighting (W)      Motion Compensation (ICP 6-DoF per object)
              w_i = f(confidence)         warp dynamic 3D → pseudo-static
                        └──────────┬──────────────────┘
                                   ▼
                    Stereo + Temporal Matching (masked/saliency-aware)
                                   │
                    Pose Init: 5-point RANSAC on {Road,Building,Pole} only
                                   │
                    Motion Compensation warp (per-object T_obj⁻¹)
                                   │
                    Full BA: hybrid objective (§6.4)
                                   │
                    Trajectory + Evaluation (ATE/RPE + inlier gain + Hessian)
```

Key shift (expert): semantics is **prior probability**, not binary delete. Parked cars contribute as `Road/Building` do; truly moving cars are either down-weighted or *compensated*.

---

## 3. Objectives

### 3.1 General Objective (`proposal §2.1`)

Build and evaluate a Stereo VO system augmented with Semantic Segmentation to reduce the impact of dynamic objects and improve accuracy and stability of camera trajectory estimation **without discarding useful static structure**.

### 3.2 Specific Objectives (`proposal §2.2`, expanded v0.2.0)

| ID | Objective | Maps to |
|---|---|---|
| O1 | Build a Stereo VO baseline (`stereo_vo/`). | FR-1..FR-6 |
| O2 | Integrate a real-time segmentation model (YOLOv8-Seg / Fast-SCNN) to produce a dynamic mask + confidence. | FR-7, FR-8, FR-9 |
| O3 | **Temporal consistency filter**: distinguish parked vs moving per semantic instance via 3-frame geometric residual. | FR-10 |
| O4 | **Adaptive soft-weighting in BA**: diagonal `W`, `w_i = f(confidence)` instead of binary `0/1`. | FR-11 |
| O5 | **Motion compensation** (stretch/breakthrough): per-object 6-DoF ICP → warp → pseudo-static BA constraints. | FR-12 |
| O6 | **Semantic saliency sampling**: density `ρ(x,y)=α(1-P_dyn)+β·Grad` to force uniform static coverage and improve Hessian conditioning. | FR-13 |
| O7 | **Depth prior** via object size regularisation `λ||Depth - D_semantic||²` to tame stereo scale drift. | FR-14 |
| O8 | Combine all with geometric verification (RANSAC) and never replace it. | FR-15 |
| O9 | Evaluate with ATE, RPE, translation/rotation, inlier gain, Hessian condition, and runtime. | `EVALUATION_PLAN.md` |
| O10 | Analyse conditions of gain/failure and accuracy-cost trade-off; compare removal vs compensation. | `EVALUATION_PLAN.md §7-§8` |

---

## 4. Research Questions

| ID | Question (`proposal §2.3` + expert extension) |
|---|---|
| RQ1 | How do clustered systematic dynamic outliers affect pose (translation vs rotation) vs random outliers? |
| RQ2 | Can semantics *plus* temporal geometry reliably separate parked vs moving instances (keep 100% of parked-car features)? |
| RQ3 | Does adaptive soft-weighting `Σ w_i||e||²` outperform hard removal in ATE/RPE and inlier count? |
| RQ4 | Does per-object motion compensation (ICP warp → pseudo-static) improve rotation accuracy and Hessian conditioning over removal? |
| RQ5 | What is the runtime vs accuracy Pareto when adding Fast-SCNN/YOLOv8-Seg + SuperPoint vs ORB? |
| RQ6 | Does semantic saliency sampling reduce degeneracy (e.g. highway) and improve `t_err` under low texture? |
| RQ7 | Does depth-size prior `λ||Depth-D_sem||²` reduce scale drift vs pure stereo? |

Each RQ maps to an experiment configuration `M1..M3 + A1..A5` — see `EVALUATION_PLAN.md §3`.

---

## 5. Scope

### 5.1 In Scope

* RGB stereo image sequences with ground-truth trajectory (primary: **KITTI Odometry** format; local `data/` has 1201 frames `image_0/`+`image_1/` + `calib.txt` + `poses.txt` + `times.txt`; evaluation expands to KITTI 00-10, focus 09-10 per expert).
* Urban / road scenes with dynamic classes: `person, car, truck, bus, motorcycle, bicycle` plus static priors `road, building, pole` for pose init (`proposal §2.4`).
* Pretrained real-time segmentation **YOLOv8-Seg or Fast-SCNN** (19 Cityscapes classes) — **no training from scratch** in base scope; confidence scores kept.
* Frame-to-frame VO with optional local BA; full SLAM loop closure deferred but architecture is BA-ready.
* Comparative baselines: geometric-only (ORB-SLAM3/VINS-Fusion style) **and** mask-only dynamic SLAM (**DS-SLAM, DynaSLAM**) to highlight compensation vs removal (expert).

### 5.2 Out of Scope (v1)

* Loop closure / global map / global bundle adjustment (tracked as future).
* LiDAR or IMU fusion (future work: stereo-IMU).
* Dense semantic mapping.
* Training a segmentation model from scratch (fine-tune allowed as stretch).
* Embedded deployment is not required for acceptance, but latency and confidence-skip logic must be measured (see §10).

### 5.3 Assumptions

* Stereo pair is calibrated and rectified; `P0..P3` projections available (`data/calib.txt`).
* Segmentation returns per-pixel label **and** confidence `c∈[0,1]`; mask `M(x,y)∈{0,1}` is derived, but confidence is passed to weighting.
* 3-frame temporal check can look back `t-2..t` (not just `t-1..t`) to avoid velocity coupling.
* Ground-truth poses are `3×4` `[R|t]` per line in `poses.txt` (KITTI), timestamps in `times.txt`.
* Per-object ICP assumes rigid body (car/pedestrian cluster) over 1-2 frames; non-rigid pedestrians are down-weighted rather than compensated.

### 5.4 Constraints

* Python + OpenCV + PyTorch stack (`proposal §4`); see `REQUIREMENTS.md §4`. Real-time target: segmentation < 40 ms/frame on GPU (YOLOv8m-Seg / Fast-SCNN) or offline precompute.
* Must satisfy `rules/github.md` — conventional commits, feature branches, PRs.
* Reproducibility: configs in `configs/`, deterministic seeds, logged runs in `experiments/`.
* Publishable framing target: ICRA/IROS / IEEE T-RO style ablation (removal vs weighting vs compensation).

---

## 6. System Architecture

### 6.1 Logical View — Expert Pipeline (real-time GPU)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              Input                                      │
│   data/image_0/*.png  data/image_1/*.png  data/calib.txt  times.txt    │
└───────────────┬───────────────────────────────┬───────────────────────────┘
                │                               │
        ┌───────▼──────────────┐      ┌────────▼──────────────────────┐
        │ Feature Tracking     │      │ Semantic Module               │
        │ SuperPoint (primary)│      │ YOLOv8-Seg / Fast-SCNN        │
        │ or enhanced ORB     │      │ 19 Cityscapes classes         │
        │ + saliency sampler  │      │ label + confidence c(x,y)     │
        │ ρ = α(1-Pdyn)+β·Grad│      └────────┬──────────────────────┘
        │ stereo_vo/          │               │
        │ feature_extraction  │      ┌────────▼─────────┐
        └───────┬─────────────┘      │ Temporal Check   │
                │                    │ 3-frame residual │
                │                    │ Car mov? Dyn:Stat│
                │                    └────────┬─────────┘
                │                             │
                └──────────┬──────────────────┘
                           ▼
              ┌─────────────────────────┐
              │ Semantic-Aware Stage    │
              │ semantic_vo/            │
              │ hard_filter.py (M2)     │  M1: bypass
              │ soft_weighting.py (M2b) │  M2: hard + temporal
              │ motion_comp.py (M3)     │  M3: + ICP warp
              │ saliency.py             │  + saliency
              └──────────┬──────────────┘
                         ▼
        ┌─────────────────────────────────┐
        │ Stereo Matching  stereo_matching│  masked/saliency-aware
        │ Triangulation    triangulation  │  Z=fB/d, ± depth prior
        │ Temporal Matching temporal_*    │  skip high-velocity class
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Pose Init (protected set)        │
        │ 5-point RANSAC on                │
        │ {Road, Building, Pole} only     │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Motion Compensation (per object) │
        │ ICP 6-DoF T_obj, warp 3D →      │
        │ pseudo-static                    │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Full BA — hybrid E (§6.4)        │
        │ Σ_static ||e||² + Σ_comp w·||e||²│
        │ + λ Σ ||Depth-D_sem||²         │
        │ + robust Huber/Tukey             │
        └──────────────┬──────────────────┘
                       ▼
        ┌─────────────────────────────────┐
        │ Trajectory + Evaluation          │
        │ evaluation/{ate,rpe}.py          │
        │ + trajectory / error curves      │
        │ + Hessian / inlier diagnostics   │
        └─────────────────────────────────┘
```

*Latency note (expert):* if `t_seg > budget`, skip semantic on low-confidence frames — VO falls back to geometric-only for that frame, never crashes.

### 6.2 Physical Code Map (`proposal App. A` → actual layout, v0.2.0)

| Logical block | File(s) | Status (2026-08-27) |
|---|---|---|
| Feature extraction + saliency | `stereo_vo/feature_extraction.py`, `stereo_vo/saliency.py` (new) | scaffold (0 B) |
| Stereo matching (masked) | `stereo_vo/stereo_matching.py` | scaffold |
| Triangulation + depth prior | `stereo_vo/triangulation.py` (+ `depth_prior` hook) | scaffold |
| Temporal matching + temporal check | `stereo_vo/temporal_matching.py`, `semantic/temporal_filter.py` (new) | scaffold |
| Pose estimation + RANSAC (protected) | `stereo_vo/pose_estimation.py` | scaffold |
| Semantic segmentation (real-time) | `semantic/segmentation.py` (YOLOv8-Seg/Fast-SCNN) | scaffold |
| Dynamic mask + confidence | `semantic/dynamic_mask.py` | scaffold |
| Hard filter (with temporal) | `semantic_vo/hard_filter.py` | scaffold (stretch: add residual gate) |
| Soft weighting (W) | `semantic_vo/soft_weighting.py` | scaffold (stretch → now **target**) |
| Motion compensation (ICP) | `semantic_vo/motion_compensation.py` (new) | to create |
| Depth prior | `semantic_vo/depth_prior.py` (new) | to create |
| Evaluation + Hessian | `evaluation/ate.py`, `evaluation/rpe.py`, `evaluation/diagnostics.py` (new) | scaffold |
| Experiments / entry | `experiments/`, `main.py` | scaffold |
| Configs & data | `configs/`, `data/{image_0,image_1,calib.txt,poses.txt,times.txt}` | `data` populated (1201) |
| Docs | `docs/` | this file |

> New modules `saliency.py`, `temporal_filter.py`, `motion_compensation.py`, `depth_prior.py`, `diagnostics.py` are introduced in `REQUIREMENTS.md §2.5` — create as `C` (could) but design hooks now.

### 6.3 Five Strategic Directions (easy → hard, expert ranking)

| # | Direction | Principle | Why it matters (40-50% loss if naive) | Difficulty | Gain focus |
|---|---|---|---|---|---|
| 1 | **Temporal Consistency Check** | Class `M(x,y)` + 3-frame geometric residual. `Car` pixel with `||e_reproj|| > τ_motion` over `t-2..t` → dynamic, else static (parked). | Keeps 100% of points on parked cars; translation `t_err` most sensitive to bogus deletion. | Easy | `t_err`, inlier count |
| 2 | **Soft-weighting in BA** | Diagonal `W`, minimize `Σ w_i ||e_i||²`, `w_i = sigmoid(confidence)` or `w_road=0.95, w_building=0.95, w_moving_car=0.3, w_ped=0.5`. Prior, not binary. | Preserves constraints, Hessian better conditioned than hard drop. | Medium | ATE, RPE-rotation |
| 3 | **Motion Compensation** ⭐ breakthrough | Per-object 6-DoF `T_obj` via ICP on semantic-labelled 3D clusters; `X_comp = T_obj⁻¹ · X_dyn` → pseudo-static BA term `Σ_comp w_sem||e||²`. | Turns 30-40% "waste" points into useful constraints; **rotation** accuracy jumps (more diverse rays). | Hard | `r_err`, Hessian, inliers |
| 4 | **Semantic Saliency Sampling** | Density `ρ(x,y)=α(1-P_dyn(x,y)) + β·||∇I||`, enforce uniform sampling on static `Road/Lane/Building` corners, suppress dense car clusters. | Prevents degeneracy on highway (features only on car ahead) and poor `H` conditioning. | Medium | Degeneracy, ATE |
| 5 | **Depth Prior via Object Size** | Regulariser `λ Σ ||Depth - D_sem||²` where `D_sem` from bbox width (car≈1.8m, person≈1.7m). Applied to stereo disparity optimisation. | Counters stereo scale drift under occlusion, stabilises `Z`. | Medium-hard | Scale drift, ATE |

*Expert ranking:* **#3 and #4 most breakthrough**. Implementation order: `1 → 2 → 4 → 5 → 3` (do 3 last, heaviest).

### 6.4 Hybrid BA Objective (design target)

```
E =  Σ_{i∈static}  || e_reproj(i) ||²_Σ
   + Σ_{j∈compensated} w_sem(j) · || e_reproj(j) ||²_Σ
   + λ Σ_{k∈prior} || Depth(k) - D_semantic(k) ||²
   (+ robust Huber/Tukey on each term)
```

* `e_reproj` — reprojection error (stereo + temporal)
* `w_sem(j)=sigmoid(c_j)` or class table `road 0.95 / building 0.95 / moving car 0.3 / pedestrian 0.5`
* `D_semantic` — size-derived depth prior from semantic bbox
* `λ` — tuned on val, logged in `configs/*.yaml`
* Jacobian now includes optional object velocity block `∂e/∂v_obj` if estimating `T_obj` jointly (expert: ask for Jacobian extension when needed).

Fallback: if motion compensation is disabled, second term vanishes → pure weighted BA (still better than hard removal).

---

## 7. Deliverables (`proposal §7`, updated v0.2.0)

| ID | Deliverable | Acceptance pointer | v0.2.0 note |
|---|---|---|---|
| D1 | Stereo VO baseline source (`stereo_vo/`) | runs on KITTI seq, `poses_pred.txt` | unchanged, now with 5-point protected init |
| D2 | Real-time segmentation + dynamic mask + confidence (`semantic/`) | per-frame mask + `c(x,y)`, YOLOv8/Fast-SCNN | **upgraded** from generic DeepLabV3 |
| D3 | Semantic-aware filtering — hard **with** temporal check (`semantic_vo/hard_filter.py`) | keeps parked-car points (RQ2) | **selective**, not blind |
| D4 | Adaptive soft-weighting + saliency sampler (`semantic_vo/soft_weighting.py`, `stereo_vo/saliency.py`) | `W` in BA, `ρ(x,y)` sampling | **new target** (was stretch) |
| D5 | Motion compensation module (`semantic_vo/motion_compensation.py`) | ICP 6-DoF → pseudo-static, inlier gain logged | **new stretch / breakthrough** |
| D6 | Evaluation pipeline (ATE,RPE,runtime **+** Hessian/inlier/FPS) | `evaluation/` + `EVALUATION_PLAN.md` | + diagnostics |
| D7 | Experiment results + trajectory visualisations | `experiments/` logs, tables, `tradeoff.png` | + DS-SLAM/DynaSLAM comparison |
| D8 | Depth-size prior (`semantic_vo/depth_prior.py`) | `λ` ablation | **new** |
| D9 | Design docs + reproducibility guide | `docs/` (this set) + `PROPOSAL_DELTA.md` |  |
| D10 | Final report / slides / demo | separate submission | ICRA/IROS framing |

---

## 8. Timeline — 16 Weeks (`proposal §6`, revised v0.2.0)

| Week | Work | Outcome | Expert link |
|---|---|---|---|
| 1 | Problem definition, objectives, RQs (now RQ1-7) | Problem statement | systematic outlier framing |
| 2 | VO & stereo geometry + robust loss limits | Theory notes | Huber/Tukey insufficiency |
| 3 | Literature review Dynamic/Semantic VO (include DS-SLAM, DynaSLAM) | Related-work matrix | baseline choice |
| 4 | Dataset + evaluation pipeline (KITTI 00-10, focus 09-10) | Data pipeline | `EVALUATION_PLAN.md §2` |
| 5 | Feature extraction/matching + saliency `ρ(x,y)` | `feature_extraction.py` + `saliency.py` | #4 |
| 6 | Stereo correspondence & 3D + depth prior hook | `triangulation.py` + `depth_prior.py` | #5 |
| 7 | Pose estimation & protected 5-point RANSAC | Baseline `pose_estimation.py` | protected set |
| 8 | Baseline evaluation (M1) | Baseline ATE/RPE | G1 |
| 9 | Real-time Segmentation (YOLOv8-Seg/Fast-SCNN) + confidence | `segmentation.py` + `dynamic_mask.py` | real-time |
| 10 | Temporal consistency filter + hard filtering v2 | `temporal_filter.py` + `hard_filter.py` | #1 |
| 11 | Soft-weighting `W` + Full BA hybrid `E` | `soft_weighting.py` + BA | #2, §6.4 |
| 12 | Motion compensation (ICP per object) — optional | `motion_compensation.py` | #3 ⭐ |
| 13 | System integration Proposed v2 (M2 vs M3) + DS-SLAM comparison | Experiment logs | G3 |
| 14 | Ablation & error analysis (A1-A5 + saliency + `λ`) | Analysis doc | §10 |
| 15 | Latency/confidence-skip logic + reproducibility pass | Final results | expert latency note |
| 16 | Report, slides, demo (ICRA/IROS framing) | Final submission | publishable |

> v0.1.0 weeks 10-12 were single "hard filter + integrate"; v0.2.0 splits into temporal → soft → compensation to de-risk hard #3.

---

## 9. Success Criteria (`proposal App. B`, tightened v0.2.0)

| Level | Criteria | Metrics gate |
|---|---|---|
| **Minimum** | Baseline + temporal-aware hard filtering + evaluation on ≥1 sequence; parked-car points **kept** (no blind delete) | M1 & M2 produce `poses_pred.txt` and ATE/RPE; `mask_ratio` vs `inlier_ratio` logged; G1 |
| **Target** | Multiple KITTI seq (incl. 09-10) + soft-weighting BA + saliency + runtime + per-sequence analysis **and** DS-SLAM/DynaSLAM comparison showing weighting > removal | Table `EVALUATION_PLAN.md §5` filled; `tradeoff.png` Pareto; G3 |
| **Stretch** | Motion compensation ICP warp + depth prior, inlier gain >20%, rotation error `r_err` down ≥15% vs hard removal; seeded runs `mean±std` | M3 vs M2 delta; Hessian condition & `r_err` in `EVALUATION_PLAN.md §4.6` |

---

## 10. Risks and Mitigations (`proposal §9`, extended)

| Risk | Impact | Mitigation |
|---|---|---|
| Segmentation latency (GPU) | Reduces FPS | YOLOv8m-Seg / Fast-SCNN; **offline precompute** fallback; confidence-based frame skip (expert) — fall back to geometric-only if `c < τ_conf` |
| Over-filtering (40-50% loss if naive) | Under-constrained pose, failure | **Temporal check** (§6.3-1) + soft-weighting (§6.3-2) + saliency sampler (§6.3-4) — never blind-delete `Car` |
| Segmentation error (sky→building) | Wrong weight / wrong warp | Skip low-confidence frames; class-agnostic residual gate; log per-class precision |
| Scene low-dynamic | Effect not measurable | Primary quant on KITTI **09-10** (most moving cars) + 1 low-dynamic control (`EVALUATION_PLAN.md §2.2`) |
| Baseline unstable | Unfair comparison | Freeze M1 before M2/M3; keep non-semantic configs identical (`EVALUATION_PLAN.md §3`) |
| ICP drift (non-rigid pedestrian) | Bad `T_obj` | Down-weight pedestrians (`w=0.5`), compensate only rigid `Car/Truck/Bus` |
| Scale drift (stereo occlusion) | ATE drift | Depth-size prior `λ||Depth-D_sem||²` (§6.3-5) as regulariser |
| Evaluation alignment error | Wrong ATE/RPE | Umeyama `SE(3)` vs `Sim(3)` flagged; KITTI `3×4` → `4×4` standardised (`EVALUATION_PLAN.md §5`) |

---

## 11. Stakeholders

* **Author:** Nguyen Lam Tan
* **Advisor:** TS. Nguyen Thanh Tuan
* **Consumer of `docs/`:** teammate / reviewer who must reproduce M1→M2→M3 without reading the `.docx`; plus future ICRA/IROS reviewer (needs inlier/Hessian evidence).

---

## 12. How to Use This Document

* Implementation must satisfy `REQUIREMENTS.md` (functional/non-functional, now with FR-10..FR-16 for temporal/soft/compensation).  
* Every experiment must follow `EVALUATION_PLAN.md` (metrics, alignment, reporting, DS-SLAM comparison) — otherwise numbers are not comparable.
* Skim `PROPOSAL_DELTA.md` for why v0.2.0 changed: systematic vs random outliers and the 40-50% feature-loss trap.

---

## 13. References

* Proposal `.docx` — `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` at repo root.
* DeepSeek VO/SLAM expert review (2026-08-26) — systematic outliers, selective compensation, 5 directions, YOLOv8/Fast-SCNN, DS-SLAM/DynaSLAM comparison, KITTI 09-10 focus.
* KITTI Odometry benchmark — stereo sequences `00-10`, `calib.txt` (`P0..P3`), `poses.txt` (12 values/line = `3×4` `[R|t]`).
* DS-SLAM (Zhang et al.), DynaSLAM (Bescos et al.) — mask-only dynamic SLAM baselines for comparison vs weighting/compensation.
* Sturm et al., *RGB-D SLAM Benchmark* (ATE/RPE); Geiger et al., *KITTI Odometry* (`t_err`, `r_err`).
* `rules/github.md` — branching and conventional commits for this repo.
