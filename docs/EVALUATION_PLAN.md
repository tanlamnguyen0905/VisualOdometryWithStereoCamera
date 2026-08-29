# Evaluation Plan — Semantic-Aware Robust Stereo Visual Odometry

> **Parent:** [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) · **Companion:** [`REQUIREMENTS.md`](./REQUIREMENTS.md)  
> **Source:** `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` §5-§6 + DeepSeek expert review + `data/` ground truth  
> **Date:** 2026-08-27 · **Version:** 0.2.0 · **Status:** Draft (improved)

This plan makes every number in the final report comparable: same data, same alignment, same metrics, same reporting contract.

---

## 1. Goal

Answer RQ1–RQ7 quantitatively (`PROJECT_DEFINITION.md §4` v0.2.0):

* RQ1 — clustered systematic vs random outlier impact on translation vs rotation
* RQ2 — parked vs moving separation via semantics + 3-frame residual
* RQ3 — soft-weighting `Σ w_i||e||²` vs hard removal (ATE/RPE + inlier gain)
* RQ4 — per-object ICP motion compensation vs removal (rotation & Hessian)
* RQ5 — runtime vs accuracy Pareto (YOLOv8-Seg/Fast-SCNN + SuperPoint vs ORB)
* RQ6 — saliency sampling `ρ(x,y)` vs degeneracy on highway
* RQ7 — depth-size prior `λ||Depth-D_sem||²` vs scale drift

The evaluation does **not** aim to prove semantics always wins; it must also surface when it does not (`proposal §10`). Expert: especially show **compensation vs removal** (mask-only DS-SLAM/DynaSLAM).

---

## 2. Datasets

### 2.1 Primary — KITTI Odometry (stereo + GT) — expanded per expert

Repo `data/` already contains one sequence in KITTI format:

| Item | Path | Format | Count / Note |
|---|---|---|---|
| Left images | `data/image_0/*.png` | `1241×376` PNG (KITTI) | 1201 frames `000000–001200` |
| Right images | `data/image_1/*.png` | same | 1201 frames |
| Calibration | `data/calib.txt` | `P0..P3` 3×4 | `f≈707.09`, `B≈0.537m` (derived) |
| Ground truth | `data/poses.txt` | `N` lines × 12 floats (`3×4` `[R\|t]`) | 1201 poses |
| Timestamps | `data/times.txt` | `N` floats (s) | `Δt≈0.103s` (~10 Hz) |

Example `calib.txt`:

```
P0: 7.07e+02 0 6.01e+02 0 ...
P1: 7.07e+02 0 6.01e+02 -3.79e+02 ...
```

**v0.2.0 per expert:** expand to **KITTI 00-10**; **09-10 are mandatory primary** for paper claim (most moving cars). If disk limited, symlink `datasets/kitti_09`, `datasets/kitti_10` and keep gitignored (`.gitignore:6`). Repo must still run on bundled `data/` alone (graceful fallback per `REQUIREMENTS.md:DR-7`).

### 2.2 Sequence Selection Strategy (expert)

* **Primary quantification:** KITTI **09 and 10** (high-dynamic, expert: "nhiều ô tô di chuyển nhất") — where systematic outliers dominate; expect largest delta vs mask-only.
* **Control:** **00 or 02** (low/medium dynamic) — expect small/zero gain; guards against "semantics hurts" case.
* **Full 00-10** — for `t_err/r_err` KITTI-devkit curve and Pareto generalisation.
* Sequences chosen **before** running M2/M3 to avoid cherry-picking. Log choice in `experiments/run.log`.

### 2.3 Baselines for Comparison (expert)

| Baseline | What it does | Why include |
|---|---|---|
| Geometric-only (this repo M1) — ORB/SuperPoint + RANSAC + Huber | No semantics | Classic lower bound; akin to ORB-SLAM3/VINS-Fusion front-end |
| Mask-only **DS-SLAM** / **DynaSLAM** replay (mask-only mode = blind hard removal) | `M==1` → delete, no weighting/compensation | Directly contrasts expert thesis: removal loses 40-50% features vs compensated method |
| **This repo M2** — temporal-aware hard (selective) | class + 3-frame residual | Shows RQ2 gain (parked kept) |
| **This repo M2b** — soft-weighting `W` | `Σ w_i||e||²` | RQ3 |
| **This repo M3** — soft + motion-compensation (ICP warp) + saliency + depth prior | hybrid `E` (§4.6) | RQ4,RQ6,RQ7 — breakthrough |

Include `scripts/run_baselines.sh --mask-only dyna` to reproduce mask-only without new code (emulates DynaSLAM).

### 2.4 Data Handling Rules

* Images are assumed **rectified**; no additional rectification in evaluation.
* GT poses: convert each `3×4` line to `4×4` by appending `[0,0,0,1]`; `T_0 = I` is origin.
* Keep original `poses.txt` untouched; predictions are written to `experiments/<run>/poses_pred.txt` in identical format.
* Confidence-gated skip: if `mean(C[M==1]) < τ_conf` or `t_seg` over budget, VO continues geometric-only for that frame; log `semantic_skipped` per `REQUIREMENTS.md:FR-13`.

---

## 3. Methods Under Test (MUT) — updated

| ID | Method | Semantic | Temporal | Weight / Compensation | RANSAC (protected) | Purpose |
|---|---|---|---|---|---|---|
| **M1** | Baseline VO | off | — | — | on (`Road/Building/Pole` init) | Reference |
| **M2** | Temporal-aware hard | YOLOv8/Fast-SCNN | 3-frame `e_reproj > τ_motion` | hard selective (keep parked) | on | RQ2 |
| **M2b** | Soft-weighting | same + `c` | same | `W` sigmoid / `w_table` → `Σ w_i||e||²` | on | RQ3 |
| **M2-mask** | Mask-only (DS/Dyna replay) | same, **no** temporal, **no** `W` | off | blind `M==1` delete | on | Contrast vs M2/M2b |
| **M3** | Full (soft + ICP warp + saliency + depth prior) | same | same | `W` + per-object `T_obj` warp → pseudo-static + `ρ` + `λ` prior → hybrid `E` | on | RQ4,RQ6,RQ7 |

All share **identical** `feature/matcher/triangulation/RANSAC` configs except semantic stage — otherwise unfair (`proposal §9` risk *Baseline not stable*).

Configs: `configs/baseline.yaml` (M1), `configs/hard_temporal.yaml` (M2), `configs/soft_weight.yaml` (M2b), `configs/motion_comp.yaml` (M3), `configs/mask_only.yaml` (M2-mask) — see `REQUIREMENTS.md:FR-28`.

---

## 4. Metrics

### 4.1 Absolute Trajectory Error (ATE)

Global consistency after optimal alignment (Umeyama `Sim(3)` or `SE(3)` — document choice per run; default `SE(3)`).

For aligned trajectories `P = {p_i}`, `Q = {q_i}` (translations):

```
ATE_rmse = sqrt( (1/N) Σ || p_i - q_i ||² )
ATE_mean, ATE_median, ATE_std, ATE_max, ATE_min
```

*Unit:* meters. *Implementation:* `evaluation/ate.py` — must match `evo_ape kitti` within 1%.

### 4.2 Relative Pose Error (RPE)

Drift per segment, as used by KITTI odometry devkit.

For relative motions `ΔP_i = Q_i⁻¹ Q_{i+Δ}`, `ΔG_i = P_i⁻¹ P_{i+Δ}` over distance/length `Δ` (or frame interval):

```
E_i = ΔG_i⁻¹ ΔP_i
RPE_trans_i = || trans(E_i) ||           [m]  (or % over path length)
RPE_rot_i   = angle( rot(E_i) )           [deg] (or deg/100m for KITTI)
```

Report:

```
RPE_trans_rmse, RPE_trans_mean, RPE_rot_mean
KITTI-style:  t_err [%], r_err [deg/100m] averaged over 100m..800m segments
```

*Implementation:* `evaluation/rpe.py`.

### 4.3 Translation & Rotation Errors (KITTI devkit style)

Same as RPE but averaged per KITTI benchmark segments. Keep naming `t_err`, `r_err` in `metrics.json`. **Split** into `t_err` and `r_err` separately — expert: compensation helps `r_err` most (more diverse rays).

### 4.4 Runtime & Latency (expert focus)

Per-frame wall time broken down:

| Stage | Key | Budget/Note |
|---|---|---|
| feature extraction (incl. saliency) | `t_feat` | SuperPoint heavier than ORB |
| semantic segmentation + mask + confidence | `t_seg` | **≤40 ms** GPU target; offline fallback |
| stereo + temporal matching (masked) | `t_match` | decreases after selective filter |
| triangulation + depth prior | `t_tri` | `+ λ` cost |
| pose init + RANSAC + ICP warp | `t_pose` | ICP per object |
| full BA hybrid | `t_ba` | weighted vs hard |
| total | `t_total` | Pareto `y = ATE` vs `x = t_total` |
| semantic skip rate | `skip_ratio` | frames with `c < τ_conf` → geometric fallback |

Report `mean, median, p95, std` in `ms` and `FPS = 1000 / mean_ms`. Report **online vs offline** (precomputed masks) both.

### 4.5 Auxiliary Diagnostics (extended)

* # features: `n_raw`, `n_after_semantic_selective`, `n_after_hard_blind` (for delta), `n_stereo_matches`, `n_temporal_matches`, `n_inliers`, `inlier_ratio`, `inlier_gain = n_inliers(M3)-n_inliers(M2-mask)`
* Dynamic mask: `mask_ratio = (#M==1)/HW`, `moving_ratio = (#M_moving==1)/HW`, `parked_kept = (#M_static_kept)/HW`
* Hessian: `hessian_cond = cond(H)`, `hessian_rank` — saliency & compensation should improve conditioning (expert #4).
* Scale: `scale_drift = |‖t‖_pred - ‖t‖_gt| / ‖t‖_gt` per 100m — depth prior should reduce.
* Failure rate: frames where `inliers < τ_inlier` (e.g. 20) or `t_seg` skipped.

### 4.6 Hybrid BA Objective (for reference)

```
E = Σ_static ||e_reproj||²_Σ
  + Σ_compensated w_sem · ||e_reproj||²_Σ
  + λ Σ ||Depth - D_semantic||²   (+ Huber/Tukey per term)
```
Log `w_table`, `λ`, `τ_motion`, `τ_conf` per run. If `motion_comp` disabled, second term vanishes.

---

## 5. Alignment & Coordinate Conventions

Rules to prevent *Evaluation mismatch* (`proposal §9`):

1. All poses are `4×4` `SE(3)` with `R∈SO(3)`, `t∈R³` in camera frame (`KITTI cam0`).
2. GT and prediction are **both** zeroed at frame 0 (`T_0 = I`) unless Umeyama alignment is explicitly enabled — then alignment is computed once over the full trajectory, not per-frame.
3. For ATE, use `SE(3)` alignment by default; if `Sim(3)` (with scale) is used, flag `aligned_with_scale: true` in `metrics.json`.
4. For RPE/KITTI `t_err/r_err`, evaluate on the **unaligned** trajectory in KITTI camera coordinates (KITTI devkit convention).
5. `evaluation/ate.py` and `evaluation/rpe.py` must expose `--align {none,se3,sim3}` and log the choice.
6. For ICP warp, object `T_obj` is in camera frame at `t-1`; warped point is `T_obj⁻¹·X`.

---

## 6. Experimental Protocol

### 6.1 Per-Run Steps

```
1. Load config YAML (M1/M2/M2b/M3) + fix seed + log w_table/λ/τ
2. Run VO over frames 0..N-1 → poses_pred.txt + per-frame diagnostics
   (if c < τ_conf: skip semantic for that frame, count skip_ratio)
3. Compute ATE (aligned) and RPE/t_err/r_err (unaligned) vs poses.txt
   + inlier_gain vs mask-only + hessian_cond + scale_drift
4. Collect runtime breakdown + skip log
5. Write experiments/<run_id>/{poses_pred.txt, metrics.json, config.yaml, trajectory.png, per_frame.csv}
6. Log git hash, hardware, torch/cv2/ultralytics versions, CUDA
```

### 6.2 Repetition

* Each `(method, sequence)` at least **1** deterministic run; if any stochasticity (RANSAC/ICP), fix seed and additionally run **3** seeds and report `mean ± std`. ICP seed especially.

### 6.3 Reporting Granularity

Do **not** reduce to a single average (`proposal §5.3`). Report:

* Per-sequence table (primary), with **09-10 highlighted**.
* Mask-only (DS/Dyna) vs selective vs soft vs compensated side-by-side for same sequence.
* Per-dynamic-level slice (`mask_ratio` quartiles).
* Full-sequence ATE/RPE **and** segmented RPE (100m..800m) curve.

### 6.4 Expected Result Tables (templates — fill TBD)

**Table 1 — Main (KITTI 09-10 focus, expert)**

| Method | Type | ATE ↓ rmse (m) | `t_err` ↓ % | `r_err` ↓ deg/100m | Inlier gain ↑ | `hessian_cond` ↓ | Runtime ↓ mean (ms) | FPS ↑ |
|---|---|---|---|---|---|---|---|---|
| M1 Baseline | geom-only | TBD | TBD | TBD | — | TBD | TBD | TBD |
| M2-mask (Dyna replay) | blind hard | TBD | TBD | TBD | 0 | TBD | TBD | TBD |
| M2 Temporal hard | selective | TBD | TBD | TBD | vs mask | TBD | TBD | TBD |
| M2b Soft | `W` | TBD | TBD | TBD | vs mask | TBD | TBD | TBD |
| M3 Full (soft+ICP) | compensated | TBD | TBD | **TBD (expect ≥15%↓)** | **+20%** | **↓** | TBD | TBD |

**Table 2 — 00-10 overview**

| Method | ATE rmse mean±std over 00-10 | `t_err` | `r_err` | FPS |
|---|---|---|---|---|
| (fill) |

Append `Δ vs M1` and `Δ vs mask-only` columns. Main claim is **M3 > M2b > M2 > M2-mask > M1** on 09-10, with **r_err** gap largest.

---

## 7. Ablation & Error Analysis (`proposal §14`, expert-expanded)

Mandatory ablations (vary one factor, keep others fixed):

| Ablation | Varies | Answers | Priority |
|---|---|---|---|
| A1 — class set | `D = {car}` vs `{car,person}` vs full 6-class + protected set `{road,building,pole}` | RQ2 | M |
| A2 — mask dilation | `r = 0,1,2` px | coverage vs over-filter | M |
| A3 — semantic `τ` + `τ_conf` | `τ=0.3,0.5,0.7` ; `τ_conf=0.2,0.5` | low-conf skip (expert) | M |
| A4 — soft `α` / `w_table` | `α=0.5,0.8,1.0` ; `w_moving_car=0.2,0.3,0.5` | RQ3,RQ5 | S |
| A5 — feature budget | `nfeatures=1000,2000,4000` ; SuperPoint vs ORB | interaction | S |
| A6 — saliency | `α,β = (1,0) vs (0.7,0.3) vs (0.5,0.5)` in `ρ` | RQ6, Hessian | S |
| A7 — depth prior `λ` | `λ=0,0.01,0.1,1.0` | RQ7, scale drift | S |
| A8 — motion-comp on/off | M3 vs M3-no-ICP (same `W`) + ICP iters `5,10,20` | RQ4, inlier gain | C (breakthrough) |

Error analysis slices:

* Scatter ATE vs `mask_ratio` / `moving_ratio` — does high dynamic occupancy correlate with M2/M2b/M3 gain vs mask-only?
* Scatter `r_err` vs `hessian_cond` — does compensation reduce degeneracy?
* Failure cases: frames where `n_inliers` collapses after **blind** mask vs selective; overlay `M` / `M_moving` / `M_static_kept`.
* Qualitative: 3 trajectory overlays (GT / best / worst) + per-frame `ate_i` / `rpe_i` / `w_i` curves.
* Latency tail: `p95 t_seg` vs `skip_ratio` vs `ATE` trade-off.

---

## 8. Trade-off & Statistical Notes

* **Pareto is the deliverable:** plot `ATE(y) vs t_total(x)` for M1/M2/M2b/M3 + mask-only + ablations; also `r_err(y) vs hessian_cond(x)`. Frontier, not single winner.
* **No p-hacking:** configs/sequence choice frozen before final runs; any post-hoc tuning → `experiments/exploratory/` (never main tables).
* For ≥3 sequences, report **paired deltas** `ATE_M3 - ATE_M2-mask` per sequence (shows systematic vs random), not grand mean.
* For paper framing: emphasise **inlier gain + rotation** over pure ATE — expert says compensation helps `r_err` most.

---

## 9. Visualization (extended)

| Artifact | Source | Output |
|---|---|---|
| 2D BEV trajectory (GT vs M1 vs M2-mask vs M2 vs M2b vs M3) | `evaluation/trajectory_visualization.py` | `trajectory.png` + `trajectory.html` (Open3D) |
| Per-frame `ate_i`, `rpe_i`, `mask_ratio`, `hessian_cond`, `skip` | `per_frame.csv` | `error_curve.png`, `diagnostics_curve.png` |
| Mask overlay samples (parked vs moving, before/after temporal) | `semantic/dynamic_mask.py` + `temporal_filter.py` debug | `samples/mask_*.png` |
| Saliency map `ρ(x,y)` vs naive density | `stereo_vo/saliency.py` debug | `samples/saliency_*.png` |
| ATE vs runtime Pareto + `r_err` vs `hessian_cond` | ablation logs | `tradeoff.png`, `hessian.png` |
| Object warp before/after (ICP inliers) | `motion_compensation.py` debug | `samples/warp_*.ply` |

All plots include sequence ID, config hash, alignment mode, and `w_table/λ` in caption/footer.

---

## 10. Tooling

| Tool | Use |
|---|---|
| `evaluation/ate.py`, `evaluation/rpe.py`, `evaluation/diagnostics.py` (this repo) | Primary + Hessian/inlier metrics; unit-tested vs `evo` |
| `evo_ape kitti` / `evo_rpe kitti` (optional) | Validate implementation |
| KITTI odometry devkit `evaluate_odometry.cpp` | Reference for `t_err/r_err`; document deviation |
| `scripts/run_baselines.sh --mask-only` | Replay DS-SLAM/DynaSLAM blind removal |
| `matplotlib` | Plots |
| `open3d` (for ICP + 3D) | Motion comp + 3D trajectory |
| Ultralytics `yolo` CLI | YOLOv8-Seg inference check |

---

## 11. Reproducibility Checklist

Each `experiments/<run_id>/` must contain:

```
config.yaml          # resolved config (with w_table, λ, τ_motion, τ_conf, α,β)
metrics.json         # {ate:{rmse,mean,median,std}, rpe:{t_err,r_err}, diagnostics:{inlier_gain,hessian_cond,scale_drift,mask_ratio,moving_ratio,skip_ratio}, runtime:{mean_ms,fps,breakdown}, git_commit, seed}
poses_pred.txt       # KITTI format
per_frame.csv        # frame, t_ms, ate_i, rpe_t_i, rpe_r_i, n_inliers, inlier_gain, mask_ratio, moving_ratio, hessian_cond, w_mean, semantic_skipped
trajectory.png
samples/ (optional)  # mask/saliency/warp
run.log              # hardware + versions + chosen sequences
```

Hardware recorded: CPU/GPU, RAM, `torch.__version__`, `cv2.__version__`, `ultralytics.__version__`, CUDA available.

Seeds: set `PYTHONHASHSEED`, `numpy`, `torch`, `cv2`, `open3d` RNG; log them.

---

## 12. Pass / Fail Gates (tightened v0.2.0)

| Gate | Condition | Maps to |
|---|---|---|
| **G1 — Runs** | M1 and **M2 (temporal-aware)** produce `poses_pred.txt` on bundled `data/` (1201) without crash | `PROJECT_DEFINITION.md §9 Minimum` |
| **G2 — Metrics** | `ate.py:1` + `rpe.py:1` + `diagnostics.py` valid (no NaN), match `evo` ±1% on fixture; `hessian_cond` computed | FR-23..26 |
| **G3 — Comparison** | Per-sequence Table 1 filled for **09 or 10** (or bundled `data/`) with mask-only vs selective vs soft + runtime + `inlier_gain` | Target |
| **G4 — Analysis** | ≥1 ablation among A1/A2/A3 + saliency or `λ` slice + error overlay present | Stretch readiness |
| **G5 — Compensation** | M3 (or at least M2b) demonstrates **r_err or Hessian improvement** over mask-only on high-dynamic seq | Breakthrough (expert) |

---

## 13. Risks Specific to Evaluation

| Risk | Mitigation |
|---|---|
| Image count mismatch (1201) vs pose count | Assert `len(images)==len(poses)` before run; fail fast |
| Calibration mismatch if new seq added (00-10) | Verify `f,B` sanity (`B≈0.54m` KITTI) per sequence; log per-seq `f,B` |
| Mask size ≠ image size | Resize with `INTER_NEAREST` and assert `H×W` equality (YOLOv8 vs OpenCV size) |
| Scale drift mistaken for improvement | Report **both** aligned ATE and unaligned RPE + `scale_drift` |
| Low-confidence segmentation (sky→building) | `τ_conf` skip; report `skip_ratio` vs ATE tail |
| ICP non-rigid ped | Down-weight ped (`w=0.5`), compensate only rigid Car/Truck/Bus |
| Cherry-picking 09-10 | Pre-register 09-10 as primary, 00 as control **before** final runs |

---

## 14. How to Run (quick reference, updated)

```powershell
# 1) Baseline (geometric-only)
python main.py --config configs/baseline.yaml --seq data --out experiments/baseline

# 2) Temporal-aware hard (selective)
python main.py --config configs/hard_temporal.yaml --seq data --out experiments/hard_temporal

# 3) Mask-only replay (DS-SLAM/DynaSLAM style, blind removal)
python main.py --config configs/mask_only.yaml --seq data --out experiments/mask_only
# or: bash scripts/run_baselines.sh --mask-only data

# 4) Soft-weighting
python main.py --config configs/soft_weight.yaml --seq data --out experiments/soft

# 5) Full compensated (soft + ICP + saliency + depth prior)
python main.py --config configs/motion_comp.yaml --seq datasets/kitti_09 --out experiments/motion_09

# 6) Evaluate (both metrics + diagnostics)
python -m evaluation.ate --gt data/poses.txt --pred experiments/baseline/poses_pred.txt --align se3
python -m evaluation.rpe --gt data/poses.txt --pred experiments/baseline/poses_pred.txt --delta 100
python -m evaluation.diagnostics --gt data/poses.txt --pred experiments/motion_09/poses_pred.txt --per-frame experiments/motion_09/per_frame.csv

# 7) Visualize + Pareto
python -m evaluation.trajectory_visualization --gt data/poses.txt --pred experiments/motion_09/poses_pred.txt --out experiments/motion_09/trajectory.png
python scripts/plot_pareto.py --runs experiments/*/metrics.json --out experiments/tradeoff.png

# 8) Ablation example (class set)
python main.py --config configs/ablations/class_car_only.yaml --seq datasets/kitti_09 --out experiments/abl_car_only
```

> Contract: CLI flags must match `REQUIREMENTS.md:IR-1`. If entry is `experiments/main.py`, keep shim `main.py` forwarding.

---

## 15. References

* `data/calib.txt`, `data/poses.txt`, `data/times.txt` — ground truth in this repo (1 seq, expand to 00-10).
* `Semantic_Aware_Robust_Stereo_Visual_Odometry_Proposal.docx` §5-§6 (metrics, timeline).
* DeepSeek VO/SLAM expert review (2026-08-26) — systematic outliers, 40-50% loss, 5 directions, YOLOv8/Fast-SCNN, KITTI 09-10, DS-SLAM/DynaSLAM comparison, latency/confidence skip.
* DS-SLAM (Zhang 2018), DynaSLAM (Bescos 2018) — mask-only dynamic SLAM baselines.
* Sturm et al., *RGB-D SLAM Benchmark* (ATE/RPE).
* Geiger et al., *KITTI Odometry* (`t_err`, `r_err`).
* Hybrid BA `E = Σ_static||e||² + Σ_comp w·||e||² + λ||Depth-D_sem||²` — `PROJECT_DEFINITION.md §6.4`.
