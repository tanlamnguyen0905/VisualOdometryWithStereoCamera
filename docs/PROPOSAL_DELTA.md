# Proposal Delta — v0.1.0 → v0.2.0 (Expert Review)

> **Date:** 2026-08-27 · **Expert:** DeepSeek VO/SLAM (single review) · **Proposal:** `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx`  
> **Docs upgraded:** [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) (v0.2.0), [`REQUIREMENTS.md`](./REQUIREMENTS.md) (v0.2.0), [`EVALUATION_PLAN.md`](./EVALUATION_PLAN.md) (v0.2.0), [`CHECKLIST.MD`](./CHECKLIST.MD)

This document explains **what changed, why, and how to verify** — so reviewers don't need to re-read the `.docx`.

---

## 1. Core Insight (Expert)

**Before (v0.1.0):** dynamic objects = "noise" → hard-mask every `Car/Person` pixel → lose 40–50% features in dense urban.

**After (v0.2.0):** dynamic objects = **systematic, clustered outliers** (whole car moves coherently). They bias LM (Huber/Tukey) off-center even with RANSAC. Solution is **Selective Motion Compensation + Adaptive Weighting** — semantics gives *class prior*, geometry gives *motion state*.

> Consequence: parked cars are **static landmarks** (keep 100%), moving cars are down-weighted or warped to pseudo-static and still constrain BA.

---

## 2. Before / After Table

| Aspect | v0.1.0 (naive) | v0.2.0 (expert) | Where to check | RQ |
|---|---|---|---|---|
| **Outlier model** | random sparse outliers → Huber handles | **clustered systematic** → Huber pulled → need class-aware prior | `PROJECT_DEFINITION.md:33` | RQ1 |
| **Filter logic** | `M(x,y)==1 → delete` blind | `M(x,y)==1 **and** 3-frame residual > τ_motion → moving` → keep parked (`PROJECT_DEFINITION.md:90` §6.3-1) | `REQUIREMENTS.md:FR-14`, `semantic/temporal_filter.py` | RQ2 |
| **BA** | binary (keep/delete) then RANSAC | diagonal `W` with `w_i = σ(c_i)` or class table `road 0.95 / moving car 0.3 / ped 0.5`; minimise `Σ w_i‖e‖²` (`PROJECT_DEFINITION.md:122` §6.4) | `REQUIREMENTS.md:FR-16`, `semantic_vo/soft_weighting.py` | RQ3 |
| **Lost inliers** | 40–50% discarded → fewer constraints, `r_err` degrades | **Motion compensation**: per-object 6-DoF `T_obj` via ICP, `X_comp = T_obj⁻¹·X` → pseudo-static term `Σ w_sem‖e‖²` — inliers **+20%** | `REQUIREMENTS.md:FR-17`, `semantic_vo/motion_compensation.py` | RQ4 |
| **Feature distribution** | ORB uniformly by response → cars dominate on highway | `ρ(x,y)=α(1-P_dyn)+β‖∇I‖` forces uniform static sampling → better Hessian conditioning (expert #4) | `REQUIREMENTS.md:FR-5`, `stereo_vo/saliency.py` | RQ6 |
| **Scale drift** | pure stereo `Z=fB/d` drifts under occlusion | `λ Σ ‖Depth - D_sem‖²` where `D_sem` from bbox width (car 1.8 m, person 1.7 m) | `REQUIREMENTS.md:FR-18`, `semantic_vo/depth_prior.py` | RQ7 |
| **BA objective** | `Σ‖e‖²` + Huber on inliers | **Hybrid** `E = Σ_static‖e‖² + Σ_comp w‖e‖² + λΣ‖Depth-D_sem‖² + robust` (`PROJECT_DEFINITION.md:122`) | `REQUIREMENTS.md:FR-21` | RQ3-7 |
| **Segmentation** | DeepLabV3+ generic | **YOLOv8-Seg / Fast-SCNN** real-time + confidence `c(x,y)` + frame-skip if `mean(c) < τ_conf` (expert latency) | `REQUIREMENTS.md:FR-10` | RQ5 |
| **Features** | ORB/SIFT | **SuperPoint** primary + ORB fallback | `REQUIREMENTS.md:FR-4` | RQ5 |
| **Init** | PnP on all features | **Protected 5-point RANSAC on {Road,Building,Pole} only** | `REQUIREMENTS.md:FR-9` | — |
| **Dataset** | 1 bundled seq (1201) | **KITTI 00-10, focus 09-10** (most moving cars) + 1 low-dynamic control | `EVALUATION_PLAN.md:31` | — |
| **Baselines** | M1 vs M2/M3 | **+ mask-only DS-SLAM/DynaSLAM replay** (`M2-mask`) to show *removal < compensation* | `EVALUATION_PLAN.md:50` §2.3 | RQ3-4 |
| **Metrics** | ATE,RPE,runtime | **+ inlier gain, `hessian_cond`, `scale_drift`, `skip_ratio`, split `r_err`** | `EVALUATION_PLAN.md:121` §4.5 | RQ4,RQ6 |
| **Ablations** | A1-A5 | **A1-A8** (+ saliency A6, depth λ A7, motion A8) | `EVALUATION_PLAN.md:190` | RQ6-7 |

---

## 3. Five Strategic Directions — How to Implement (in priority order)

Expert ranking: **#3 (Motion Compensation) and #4 (Saliency) most breakthrough**, but dependency order is `1 → 2 → 4 → 5 → 3`.

### 1 — Temporal Consistency Check (easy)

* **Formula:** for pixel `p` in `M=Car/Person`, compute `e = ‖ π(T·X_{t-2}) - x_t ‖` over `t-2..t` (skip `t-1→t` to avoid coupling).  
* **Config:** `temporal.tau_motion` (px), `temporal.window=3` in `configs/hard_temporal.yaml`.  
* **File:** `semantic/temporal_filter.py:1` (new) — called from `semantic/dynamic_mask.py:1`.  
* **Accept:** parked-car clip: 0% flagged moving; moving-car clip: >80% flagged.

### 2 — Soft-weighting in BA (medium, now Target not Stretch)

* **Weights:** `w_i = sigmoid(k·(c_i-0.5))` or class LUT `road:0.95, building:0.95, pole:0.90, parked_car:0.90, moving_car:0.30, pedestrian:0.50`.  
* **In BA:** replace `Σ e² → Σ w_i e²` with `sqrt(w_i)` on Jacobian row; keep Huber residual scaling.  
* **File:** `semantic_vo/soft_weighting.py:1` used by `stereo_vo/pose_estimation.py:1`.  
* **Ablations:** `A4` sweeps `α (=k)` and LUT.

### 3 — Motion Compensation (hard, breakthrough)

* **Per instance:** connected components of `M_moving` → 3D cluster `Pts_t-1`, `Pts_t` → ICP (Open3D or `scipy.spatial.cKDTree` + SVD) → `T_obj ∈ SE(3)`.  
* **Warp:** `X_pseudo = T_obj⁻¹ · X_dyn` added to BA with same `w_sem`. Non-rigid `Person` skipped (only down-weight).  
* **Files:** `semantic_vo/motion_compensation.py:1` (new) → `stereo_vo/triangulation.py:1` / `pose_estimation.py:1`.  
* **Gain:** inliers +20% vs blind mask; `r_err` ↓ ≥15% expected on KITTI 09.

### 4 — Semantic Saliency Sampling (medium)

* **Map:** `ρ(x,y) = α·(1 - P_dyn(x,y)) + β·‖∇I‖` normalised; sample `nfeatures` by `ρ`-weighted NMS.  
* **Config:** `saliency.alpha`, `saliency.beta` in `configs/*.yaml`.  
* **File:** `stereo_vo/saliency.py:1` (new) called by `feature_extraction.py:1`.  
* **Metric:** feature spatial variance on static regions, `hessian_cond` ↓ on highway.

### 5 — Depth Prior via Object Size (medium-hard)

* **Prior:** `D_sem = f·W_obj / w_bbox` (focal `f`, real width `W_obj≈1.8m`, bbox width `w_bbox` px) → regulariser `λ‖Depth - D_sem‖²`.  
* **Tuning:** `depth_prior.lambda` sweep `A7: 0,0.01,0.1,1.0`.  
* **File:** `semantic_vo/depth_prior.py:1`.

---

## 4. Pipeline Change (diagram diff)

**v0.1.0:**

```
Stereo → Feature (ORB) → Semantics (DeepLab) → M → Hard/Soft → Matching → RANSAC → BA → traj
```

**v0.2.0 (expert, PROJECT_DEFINITION.md:90 §6.1):**

```
Stereo → Feature (SuperPoint + ρ) ─┐
                                   ├→ Selective Filter (M + 3-frame residual) → W / ICP warp
       → Semantics (YOLOv8/Fast-SCNN + c) ─┘                ↓
                                   → Masked Matching → Protected 5-pt RANSAC → Full Hybrid BA E → traj + diag
```

Latency note: confidence-gated frame skip falls back to geometric-only.

---

## 5. Why This Matters for Your Report / Publication

* **Publishable framing (ICRA/IROS/T-RO):** claim is not "semantics always wins" but **compensation > weighting > selective hard > blind removal > geometric-only** on high-dynamic 09-10, with Pareto vs runtime.
* **Numbers to target (v0.2.0 §9 Stretch):** `r_err` ↓ ≥15% vs mask-only, inlier gain +20%, Hessian condition ↓, scale drift ↓ — not just ATE.
* **Required comparison (expert):** include **DS-SLAM and DynaSLAM** mask-only mode (`M2-mask`) — `scripts/run_baselines.sh:1`. Without it, reviewer asks "why not just remove?".

---

## 6. Migration Checklist for Implementers

* [ ] Read `PROJECT_DEFINITION.md:90` §6.3 before touching `semantic_vo/`.
* [ ] Implement `FR-14` (temporal) before `FR-16` (soft) — parked-car retention must be verified first.
* [ ] Create new modules (all `C` but hooks now): `stereo_vo/saliency.py:1`, `semantic/temporal_filter.py:1`, `semantic_vo/motion_compensation.py:1`, `semantic_vo/depth_prior.py:1`, `evaluation/diagnostics.py:1`.
* [ ] Add `ultralytics` + `open3d` (or `scipy` ICP) to `requirements.txt:1`.
* [ ] Add 4 configs: `hard_temporal.yaml`, `mask_only.yaml`, `soft_weight.yaml`, `motion_comp.yaml` per `REQUIREMENTS.md:FR-28`.
* [ ] Extend `EVALUATION_PLAN.md:50` Table 1 — never regress to 3-row M1/M2/M3 only; keep mask-only column.
* [ ] Log `w_table, λ, τ_motion, τ_conf, α,β` in every `metrics.json:1` per `EVALUATION_PLAN.md:241` §11.

---

## 7. Risks Added by v0.2.0 (and fixes)

| New risk | Mitigation (where documented) |
|---|---|
| YOLOv8 latency | ≤40 ms budget, offline `data/masks/` fallback, `τ_conf` skip (`REQUIREMENTS.md:FR-13`, `NFR-2`) |
| ICP drift on pedestrians | Down-weight not warp `Person` (`REQUIREMENTS.md:FR-17`) |
| Jacobian with object velocity | Document `∂e/∂v_obj` block in `pose_estimation.py:1` — ask expert for math if joint estimation |
| Segmentation error sky→building | `τ_conf` skip + per-class precision log (`PROJECT_DEFINITION.md:244` Row 2) |

---

## 8. References

* Expert review file — pasted by user 2026-08-27 (systematic outliers, 5 directions, KITTI 09-10, DS-SLAM/DynaSLAM).
* `PROJECT_DEFINITION.md:33` §2.2 systematic outlier framing.
* `EVALUATION_PLAN.md:31` KITTI 09-10 focus.
* `PROPOSAL_DELTA.md` is the only file that describes *delta*; the `.docx` itself is untouched.
