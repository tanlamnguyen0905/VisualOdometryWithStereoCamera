# Checklist — Semantic-Aware Robust Stereo Visual Odometry in Dynamic Environments

> **Sources:** [`docs/PROJECT_DEFINITION.md:1`](docs/PROJECT_DEFINITION.md) (v0.2.0) · [`docs/REQUIREMENTS.md:1`](docs/REQUIREMENTS.md) (v0.2.0) · [`docs/EVALUATION_PLAN.md:1`](docs/EVALUATION_PLAN.md) (v0.2.0) · [`docs/PROPOSAL_DELTA.md:1`](docs/PROPOSAL_DELTA.md) · [`rules/github.md:1`](rules/github.md)  
> **Date:** 2026-08-27 · **Version:** 0.2.0 · **Maintainer:** Nguyen Lam Tan  
> **Data:** `data/image_0/` 1201 PNG · `data/image_1/` 1201 PNG · `data/calib.txt:1` P0..P3 · `data/poses.txt:1` 1201×12 · `data/times.txt:1` → expand to KITTI 00-10 (focus 09-10 expert)

## How to Use

* Check only when **Verify** satisfied and **Evidence** (file / log / run ID) filled.
* Priority: **M** must (Minimum), **S** should (Target), **C** could (Stretch) — see `docs/PROJECT_DEFINITION.md:234`.
* Verification: **I** inspection · **D** demonstration · **T** test · **E** evaluation.
* Update in same PR as code (per `rules/github.md:63`).

Legend: `- [ ]` todo · `- [x]` done

---

## 0. Project Setup & Hygiene

| # | Pri | Task | Verify | Evidence |
|---|---|---|---|---|
| 0.1 | M | `docs/` renders (no broken links `PROPOSAL_DELTA.md:1`) | I | `docs/PROJECT_DEFINITION.md:5` |
| 0.2 | M | `.gitignore:1` covers `__pycache__/`, `*.py[cod]`, `data/`, `datasets/`, `data/masks/`, `checkpoints/`, `weights/`, `*.pth` | I | `.gitignore:1`, `REQUIREMENTS.md:DR-5` |
| 0.3 | M | `data/` not committed (`git ls-files` clean) | I | `git status --ignored` |
| 0.4 | M | `requirements.txt` pins `torch`, `ultralytics` (YOLOv8), `opencv-python`, `open3d` (ICP), `numpy`, `scipy`, `matplotlib`, `pyyaml`, `pytest` per `REQUIREMENTS.md:94` §4 | I | `requirements.txt` |
| 0.5 | M | `main.py:1` canonical entry (empty `main` removed / shim documented `REQUIREMENTS.md:127` IR-5) | I | `main.py` |
| 0.6 | M | Import smoke `import stereo_vo; import semantic; import evaluation` w/o cycle (NFR-3) | T | `python -c "..."` |

- [x] 0.1 docs v0.2.0 exist (PROJECT_DEFINITION 289, REQUIREMENTS 151, EVALUATION 274 lines + DELTA 96)
- [x] 0.2 `.gitignore:1` covers `data/masks/`, `datasets/`, `experiments/*/`, `.venv/` (verified `git check-ignore -v data/sequences/00/image_0/000000.png` → `.gitignore:11:data/`)
- [x] 0.3 `data/` not committed — `git ls-files --others --ignored` shows `data/sequences/...` ignored; `git check-ignore -v data/sequences/00/image_0/000000.png` → ok
- [x] 0.4 `requirements.txt:1` pins `torch==2.7.1+cu118`, `opencv-python==5.0.0.93`, `numpy==2.5.1`, `ultralytics==8.4.104`, `PyYAML==6.0.3`, `matplotlib`, `scipy`, `pytest==9.1.1` (+ notes for `open3d`, `kornia`)
- [x] 0.5 `main.py:1` canonical CLI per `REQUIREMENTS.md:127` IR-1 — `python main.py --help` ok; `python main.py --seq data --dry-run` validates kitti_root 4541 frames, `kitti_sequence` path, `calib P0/P1` check
- [x] 0.6 smoke `python -c "import stereo_vo; import semantic; import semantic_vo; import evaluation"` → ok (exit 0, 4/4 imports)

---

## 1. Documentation (D7/D9)

| # | Pri | Task | Verify | Evidence |
|---|---|---|---|---|
| 1.1 | M | `PROJECT_DEFINITION.md:1` v0.2.0 §6.3 five directions + hybrid `E` + YOLOv8 pipeline | I | §6.1 diagram `PROJECT_DEFINITION.md:90` |
| 1.2 | M | `REQUIREMENTS.md:1` FR-1..FR-31, NFR-1..7, DR-1..7, IR-1..6 stable | I | `REQUIREMENTS.md:14` |
| 1.3 | M | `EVALUATION_PLAN.md:1` v0.2.0 KITTI 09-10 + DS-SLAM masks + G1-G5 | I | §2.1, §12 |
| 1.4 | M | `PROPOSAL_DELTA.md:1` before/after + 5-direction impl guide | I | `PROPOSAL_DELTA.md:20` |
| 1.5 | S | `README.md:1` from 0 lines → overview + quick-start `python main.py --config configs/baseline.yaml --seq data` | I | `README.md` |
| 1.6 | M | Docstrings `Args/Returns` + Jacobian `∂e/∂v_obj` when FR-17 on (NFR-5) | I | `pydocstyle` |

- [x] 1.1-1.4 v0.2.0 docs done
- [ ] 1.5 rewrite `README.md`
- [ ] 1.6 docstring policy

---

## 2. Data & Calibration — FR-1..FR-3, DR-1..DR-7

| # | Pri | Task | File | Verify |
|---|---|---|---|---|
| 2.1 | M | Load `image_0`+`image_1` timestamp-ordered via `times.txt` | loader | T,D FR-1 |
| 2.2 | M | Parse `calib.txt` P0..P3 → `K,f,cx,cy,B`; `f≈707.09,B≈0.537` | calibration | T FR-2 |
| 2.3 | M | Parse `poses.txt` 1201×12 → 4×4 SE(3), `T0=I` | `evaluation/` helpers | T FR-3 |
| 2.4 | M | Fail-fast `len(image_0)==len(image_1)==len(poses)==len(times)==1201` | loader | T `EVALUATION_PLAN.md:273` |
| 2.5 | M | Rectified assumption documented | I | `EVALUATION_PLAN.md:56` |
| 2.6 | S | KITTI 09-10 symlinked `datasets/kitti_09` else graceful on bundled `data/` only (DR-7) | `datasets/` | I |

- [ ] 2.1 loader
- [ ] 2.2 calib parser
- [ ] 2.3 pose parser
- [ ] 2.4 assert test `tests/test_data.py`
- [ ] 2.6 KITTI 09-10 added

---

## 3. Stereo VO Baseline (+ Saliency & Protected Init) — FR-4..FR-9 (O1, W5-7)

| # | Pri | Task | File | Acceptance (REQUIREMENTS.md:31) | Verify |
|---|---|---|---|---|---|
| 3.1 | M | Feature **SuperPoint** primary (or ORB/SIFT) via `configs: feature.type` | `stereo_vo/feature_extraction.py:1` (0 B) | ≥500 kpts on KITTI, dim correct | T,E |
| 3.2 | S | **Saliency** `ρ=α(1-P_dyn)+β‖∇I‖` (expert #4) | `stereo_vo/saliency.py:1` (new, 0 B) | static-region variance ↑≥30% vs naive; `α,β` in YAML | T |
| 3.3 | M | Stereo matching masked/saliency-aware, ratio 0.75, L-R check | `stereo_vo/stereo_matching.py:1` | ≥60% matches, `f,B` used | T |
| 3.4 | M | Triangulation `Z=fB/d` + hook for depth prior FR-18 | `stereo_vo/triangulation.py:1` | `d=10→Z≈38m ±1%` | T |
| 3.5 | M | Temporal matching with `P_dyn`-averaged velocity gate | `stereo_vo/temporal_matching.py:1` | ≥100 3D-2D pairs | T |
| 3.6 | M | Pose via `solvePnPRansac` **protected 5-pt on {Road,Building,Pole}** (expert) | `stereo_vo/pose_estimation.py:1` | inliers>30, `poses_pred.txt` | T,E |
| 3.7 | M | Config-driven (NFR-4) | `stereo_vo/*.py` | no hard-coded thresholds | I |
| 3.8 | S | Tests | `tests/test_stereo_vo.py` | per matrix `REQUIREMENTS.md:153` | T |

- [ ] 3.1 SuperPoint/ORB
- [ ] 3.2 `saliency.py` (new)
- [ ] 3.3-3.6 baseline
- [ ] 3.8 tests

---

## 4. Semantic (Real-time + Confidence) — FR-10..FR-13 (O2, W9)

| # | Pri | Task | File | Acceptance | Verify |
|---|---|---|---|---|---|
| 4.1 | M | **YOLOv8-Seg** or **Fast-SCNN** → `label H×W uint8 + confidence H×W float32` (19 Cityscapes) | `semantic/segmentation.py:1` (0 B) | `000000.png` → maps | T,D |
| 4.2 | M | **Dynamic mask+confidence** `M,C,P_dyn` for `D={person,car,truck,bus,motorcycle,bicycle}` + protected `{road,building,pole}` | `semantic/dynamic_mask.py:1` | car bbox >5% ones | T |
| 4.3 | S | Offline cache `python -m semantic.segmentation --offline` → `data/masks/` 1:1 | `semantic/segmentation.py` | 1201 masks | D |
| 4.4 | M | `INTER_NEAREST` resize + `H×W` assert; confidence-gated skip `if mean(C)<τ_conf → geometric-only` (expert latency) | `semantic/segmentation.py:1` | skip logged `semantic_skipped` | T |
| 4.5 | S | CUDA auto + CPU fallback (CR-4) | `semantic/segmentation.py` | CPU run | T |

- [ ] 4.1 YOLOv8/Fast-SCNN
- [ ] 4.2 mask+confidence
- [ ] 4.3 offline cache
- [ ] 4.4 `INTER_NEAREST` + skip logic
- [ ] 4.5 device

---

## 5. Selective Semantic Stage — FR-14..FR-21 (O3-O7, W10-12) — expert 5 directions

| # | Pri | Task | File | Acceptance | Verify |
|---|---|---|---|---|---|
| 5.1 | M | **Temporal check** (#1 easy): 3-frame `e_reproj` over `t-2..t`, `>τ_motion`→moving else static (keep parked 100%) | `semantic/temporal_filter.py:1` (new) | parked 0% moving, moving >80% | T,E |
| 5.2 | M | **Hard v2 selective**: drop iff `M==1 && is_moving` + dilation `r` | `semantic_vo/hard_filter.py:1` | 100 pts on parked →100 kept; moving →70 | T |
| 5.3 | S | **Soft weighting** (#2 Target): `W` sigmoid / LUT `road0.95/moving_car0.3/ped0.5`; `Σ w_i‖e‖²` in BA | `semantic_vo/soft_weighting.py:1` | ATE ≤ hard, `w∈[0.3,0.95]` | T,E |
| 5.4 | C | **Motion compensation** (#3 breakthrough): per-instance `T_obj` ICP → `X_comp=T_obj⁻¹X` → `Σ w_sem‖e‖²` (rigid Car/Truck/Bus only) | `semantic_vo/motion_compensation.py:1` (new) | inliers +20% vs blind, `r_err↓≥15%` on 09 | T,E |
| 5.5 | C | **Depth prior** (#5): `λ‖Depth-D_sem‖²` via bbox width | `semantic_vo/depth_prior.py:1` (new) | scale drift ↓ | T,E |
| 5.6 | M | **Ordering**: saliency-sampled → selective filter → compensated → matching → protected RANSAC → hybrid BA `E` (`PROJECT_DEFINITION.md:122`) | integration | count < raw before matcher | T |
| 5.7 | M | Hybrid `E` backward-compatible (disabling comp/prior still valid) FR-21 | `pose_estimation.py:1` | `λ=0` / `comp off` runs | T |
| 5.8 | S | Tests `tests/test_semantic_vo.py` + temporal | `tests/` | per matrix | T |

- [ ] 5.1 `temporal_filter.py` (new)
- [ ] 5.2 hard v2
- [ ] 5.3 soft weighting (now Target)
- [ ] 5.4 `motion_compensation.py` (breakthrough, C)
- [ ] 5.5 `depth_prior.py`
- [ ] 5.6 ordering + protected RANSAC
- [ ] 5.7 hybrid `E`
- [ ] 5.8 tests

> Order: `1 → 2→Target (soft) → 4 (saliency) → 5 → 3 (ICP last)` per `PROPOSAL_DELTA.md:30`.

---

## 6. Trajectory & Evaluation — FR-22..FR-27 (O9, W8/W12-13)

| # | Pri | Task | File | Acceptance | Verify |
|---|---|---|---|---|---|
| 6.1 | M | Accumulate `T_0..T_N`, `T0=I`, `poses_pred.txt` 12-val | `main.py:1` | 1201 lines | T |
| 6.2 | M | ATE UMeyama SE(3)/Sim(3) → rmse/mean/median/std; `evo_ape ±1%` | `evaluation/ate.py:1` (0 B) | `EVALUATION_PLAN.md:80` | T |
| 6.3 | M | RPE `t_err`/`r_err` 100..800m KITTI | `evaluation/rpe.py:1` | devkit match | T |
| 6.4 | M | Runtime breakdown `t_feat,t_seg,t_match,t_tri,t_pose,t_ba,t_total` + `FPS` + `skip_ratio` + offline vs online | logger | FR-25 | E |
| 6.5 | S | Diagnostics `diagnostics.py`: `inlier_gain, hessian_cond, scale_drift, mask_ratio, moving_ratio, parked_kept` | `evaluation/diagnostics.py:1` (new) | `EVALUATION_PLAN.md:133` | I |
| 6.6 | S | Viz `trajectory.png` + `error_curve.png` + `tradeoff.png` + `hessian.png` + samples `mask_*/saliency_*` | `evaluation/trajectory_visualization.py:1` | FR-27 | D |
| 6.7 | M | Flags `--align {none,se3,sim3}` logged | `evaluation/*.py` | `EVALUATION_PLAN.md:149` | I |

- [ ] 6.1 trajectory
- [ ] 6.2 `ate.py`
- [ ] 6.3 `rpe.py`
- [ ] 6.4 runtime (≤40 ms `t_seg` budget)
- [ ] 6.5 `diagnostics.py` (new)
- [ ] 6.6 viz (missing — to add)
- [ ] 6.7 flags

---

## 7. Experiment Orchestration — FR-28..FR-31, IR-1..IR-6

| # | Pri | Task | File | Acceptance | Verify |
|---|---|---|---|---|---|
| 7.1 | M | Configs `baseline.yaml` (M1), `hard_temporal.yaml` (M2), `soft_weight.yaml` (M2b), `motion_comp.yaml` (M3), `mask_only.yaml` (M2-mask, Dyna replay) | `configs/` (missing) | 4-5 YAMLs | I |
| 7.2 | M | Schema `REQUIREMENTS.md:FR-29`: `feature.type∈{superpoint,orb,sift}`, `saliency.{alpha,beta}`, `ransac.protected_classes`, `semantic.{model, tau_conf, tau_motion}`, `soft_weight.table`, `motion_comp.{enabled, icp_iters}`, `depth_prior.lambda` | `configs/*.yaml` | validated | T |
| 7.3 | M | CLI `python main.py --config ... --seq data [--frames] [--offline-masks] [--no-compensation]` IR-1 | `main.py:1` | no hard-coded | D |
| 7.4 | M | Output `experiments/<run_id>/{poses_pred.txt, metrics.json, config.yaml, trajectory.png, per_frame.csv, run.log}` + `samples/` | `experiments/` | 6+ files | I |
| 7.5 | S | `metrics.json` + `per_frame.csv` extended: `ate, rpe, diagnostics.inlier_gain, hessian_cond, scale_drift, w_mean, mask_ratio, moving_ratio, skip_ratio, git_commit, seed` | `metrics.json` | `EVALUATION_PLAN.md:241` | I |
| 7.6 | M | `scripts/run_baselines.sh --mask-only` for DS/Dyna comparison IR-6 | `scripts/run_baselines.sh:1` (new) | replay blind | I |
| 7.7 | S | Seeds `PYTHONHASHSEED,numpy,torch,cv2` logged | `main.py` | `EVALUATION_PLAN.md:258` | I |

- [ ] 7.1 create 4-5 configs
- [ ] 7.2 schema
- [ ] 7.3 CLI
- [ ] 7.4 output
- [ ] 7.5 extended metrics
- [ ] 7.6 `run_baselines.sh`
- [ ] 7.7 seeds

---

## 8. Methods Under Test (MUT) — `EVALUATION_PLAN.md:64`

| ID | Method | Semantic | Temporal | Weight/Comp | RANSAC protected | Config |
|---|---|---|---|---|---|---|
| M1 | Baseline | off | — | — | on | `baseline.yaml` |
| M2 | Temporal hard (selective) | YOLOv8/Fast-SCNN | 3-fr | hard selective | on | `hard_temporal.yaml` |
| M2-mask | Mask-only (DS/Dyna replay) | same | off | blind `M==1→delete` | on | `mask_only.yaml` |
| M2b | Soft | same | 3-fr | `W` | on | `soft_weight.yaml` |
| M3 | Full (soft+ICP+saliency+depth prior) | same | 3-fr | `W`+`T_obj` warp+`ρ`+`λ` | on | `motion_comp.yaml` |

- [ ] M1 on `data/` 1201 without crash (G1)
- [ ] M2 selective (parked kept)
- [ ] M2-mask blind (contrast)
- [ ] M2b soft
- [ ] M3 compensated (breakthrough, C)

> Same non-semantic configs for all; else `EVALUATION_PLAN.md:72` unfair.

---

## 9. Evaluation Gates G1..G5 — `EVALUATION_PLAN.md:260`

| Gate | Condition | Maps to | Verify |
|---|---|---|---|
| G1 | M1 & M2 produce `poses_pred.txt` on 1201 | Minimum `PROJECT_DEFINITION.md:234` | D |
| G2 | `ate.py`+`rpe.py`+`diagnostics.py` valid, `evo±1%`, `hessian_cond` computed | FR-23..26 | T |
| G3 | Table 1 `EVALUATION_PLAN.md:178` filled for **09 or 10** (or `data/`) mask-only vs selective vs soft + runtime + `inlier_gain` | Target | E |
| G4 | ≥1 ablation A1/A2/A3 + error overlay present | Stretch readiness | I |
| G5 | M3 or M2b shows `r_err` or Hessian gain over mask-only on high-dynamic seq | Breakthrough (expert) | E |

- [ ] G1 runs
- [ ] G2 metrics
- [ ] G3 table 09-10 (mask-only column mandatory)
- [ ] G4 ablation
- [ ] G5 compensation vs removal

---

## 10. Ablation & Error Analysis — `EVALUATION_PLAN.md:190`

| ID | Varies | Answers | Pri | Verify |
|---|---|---|---|---|
| A1 | class set `{car}` vs `{car,person}` vs 6-class + protected | RQ2 | M | E |
| A2 | dilation `r=0,1,2` | over-filter | M | E |
| A3 | `τ=0.3,0.5,0.7` + `τ_conf=0.2,0.5` | skip logic | M | E |
| A4 | `α,k` + `w_moving_car=0.2,0.3,0.5` | RQ3,5 | S | E |
| A5 | `nfeatures=1000,2000,4000`, SuperPoint vs ORB | interaction | S | E |
| A6 | saliency `α,β=(1,0) vs (0.7,0.3) vs (0.5,0.5)` | RQ6 Hessian | S | E |
| A7 | depth `λ=0,0.01,0.1,1.0` | RQ7 scale | S | E |
| A8 | motion on/off + ICP iters 5,10,20 | RQ4 inlier gain | C | E |

Slices:
- [ ] ATE vs `mask_ratio`/`moving_ratio` + `r_err` vs `hessian_cond` scatters
- [ ] Failure `n_inliers<20` overlay: `M` / `M_moving` / `M_static_kept`
- [ ] 3 trajectory overlays (GT/best/worst) + `w_i` curves
- [ ] Pareto `ATE vs t_total` + `r_err vs hessian_cond`

---

## 11. Reproducibility — `EVALUATION_PLAN.md:241` + NFR-1..NFR-7

| # | Pri | Task | Verify |
|---|---|---|---|
| 11.1 | M | Each run logs `config.yaml`, `metrics.json` (with `w_table,λ,τ_motion,τ_conf,α,β`), `per_frame.csv` (with `hessian_cond,w_mean,skip`), `run.log` (HW + `ultralytics` ver) | I |
| 11.2 | M | Same `config+seed` → ATE ±1% (NFR-1) | T |
| 11.3 | S | `mean/median/p95 t_seg` + `skip_ratio` logged, no silent fallback (NFR-2, budget ≤40ms) | E |
| 11.4 | M | `PYTHONHASHSEED,numpy,torch,cv2,open3d` set & logged | I |
| 11.5 | M | HW `cpu/gpu,ram,torch/cv2/ultralytics/cuda` logged | I |
| 11.6 | S | 09-10 primary pre-registered before final runs (no p-hacking) | I |
| 11.7 | M | Low-confidence per-class precision logged | I |

- [ ] 11.1-11.7

---

## 12. 16-Week Timeline — `PROJECT_DEFINITION.md:208` (v0.2.0)

| Week | Work | Outcome | Done | Evidence |
|---|---|---|---|---|
| 1 | Problem + RQ1-7 (systematic outlier framing) | Problem statement | [x] | `PROJECT_DEFINITION.md:1` |
| 2 | VO geometry + robust loss limits (Huber insufficiency) | Theory | [ ] |  |
| 3 | Lit review incl. DS-SLAM/DynaSLAM | Matrix | [ ] |  |
| 4 | Dataset 00-10 + eval pipeline | Pipeline | [ ] | §2, §6 |
| 5 | Feature SuperPoint + saliency `ρ` | `saliency.py` | [ ] | §3 |
| 6 | Stereo 3D + depth prior hook | `depth_prior.py` | [ ] | §3, FR-18 |
| 7 | Protected 5-pt RANSAC pose | `pose_estimation.py` | [ ] | §3 |
| 8 | Baseline M1 eval | ATE/RPE | [ ] | G1 |
| 9 | YOLOv8-Seg/Fast-SCNN + confidence | `segmentation.py` | [ ] | §4 |
| 10 | Temporal filter + hard v2 selective | `temporal_filter.py` | [ ] | §5 #1 |
| 11 | Soft `W` + hybrid BA `E` | `soft_weighting.py` | [ ] | §5 #2 |
| 12 | Motion compensation ICP (optional) | `motion_compensation.py` | [ ] | §5 #3 ⭐ |
| 13 | Integration M2 vs M2b vs M3 + Dyna comparison | Logs | [ ] | G3 |
| 14 | Ablation A1-A8 + error | Analysis | [ ] | §10 |
| 15 | Latency/skip + reproducibility | Final results | [ ] | §11 |
| 16 | Report/slides (ICRA framing) | Submission | [ ] |  |

---

## 13. Git / GitHub — `rules/github.md:5`

| # | Pri | Task | Verify |
|---|---|---|---|
| 13.1 | M | Branch `<loại>/<mô-tả>-kebab-case` never `main` | `git branch` |
| 13.2 | M | Commit `<type>(<scope>): <mô tả>` ≤50 chars, lower, present | `git log` |
| 13.3 | M | One commit = one logic (`rules/github.md:63`) | `git diff --stat` |
| 13.4 | M | No `.env` secrets | `git ls-files` |
| 13.5 | M | No `push --force` on `main` | I |
| 13.6 | S | PR <400 lines, ≥1 approval, squash | PR |
| 13.7 | M | Conflict `git pull origin main` + remove `<<<<<<<` | I |

- [ ] 13.1-13.7

---

## 14. Risk Watch — `PROJECT_DEFINITION.md:244` (v0.2.0)

| Risk | Trigger | Mitigation | Watched |
|---|---|---|---|
| Segmentation latency | `t_seg>40ms` | YOLOv8n/Fast-SCNN or `data/masks/` offline, `τ_conf` skip | [ ] |
| 40-50% loss (blind mask) | `n_after <100` or `failure>5%` | temporal (#1) + soft (#2) + saliency (#4); never blind `Car` | [ ] |
| Seg error sky→building | per-class precision ↓ | low-conf frame skip, residual gate | [ ] |
| Low dynamic | `mask_ratio<2%` | primary on **09-10** `EVALUATION_PLAN.md:48` | [ ] |
| Baseline unstable | ATE variance >10% | freeze M1 before M2 | [ ] |
| ICP non-rigid ped | `T_obj` jitter | ped `w=0.5` only, warp rigid cars only | [ ] |
| Scale drift | `scale_drift>2%` | `λ` prior (#5) | [ ] |
| Alignment mismatch | ATE vs RPE contradict | both aligned ATE + unaligned RPE + `scale_drift` | [ ] |

---

## 15. Final Acceptance — `PROJECT_DEFINITION.md:234` + `REQUIREMENTS.md:165`

Minimally **accepted** iff:

- [ ] M1 + temporal-aware M2 + eval run on `data/` 1201 → `poses_pred.txt`×2 (G1) **with parked-car points kept** (not blind)
- [ ] `ate.py:1`+`rpe.py:1`+`diagnostics.py:1` valid + `evo` match (G2)
- [ ] `python main.py --config configs/<name>.yaml --seq data` reproduces (`REQUIREMENTS.md:130` IR-1)
- [ ] `docs/`+`PROPOSAL_DELTA.md:1` let new reviewer reproduce M1→M2→M2b without `.docx`

Target / Stretch / Breakthrough:
- [ ] G3 mask-only vs selective vs soft on **09-10** + `inlier_gain` + `tradeoff.png`
- [ ] G4 ≥1 ablation A1/A2/A3
- [ ] G5 soft/compensated shows `r_err` or Hessian gain over mask-only on high-dynamic (expert breakthrough)

---

## Appendix — Quick Commands (v0.2.0)

```powershell
# 0) Setup
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt  # must include ultralytics, open3d, kornia/superpoint

# 1) Smoke + tests
python -c "import stereo_vo; import semantic; import evaluation; print('ok')"
pytest -q

# 2) Baselines (v0.2.0)
python main.py --config configs/baseline.yaml --seq data --out experiments/baseline
python main.py --config configs/hard_temporal.yaml --seq data --out experiments/hard_temporal
python main.py --config configs/mask_only.yaml --seq data --out experiments/mask_only
python main.py --config configs/soft_weight.yaml --seq data --out experiments/soft
python main.py --config configs/motion_comp.yaml --seq datasets/kitti_09 --out experiments/motion_09

# 3) Evaluate + diagnostics + Pareto
python -m evaluation.ate --gt data/poses.txt --pred experiments/baseline/poses_pred.txt --align se3
python -m evaluation.rpe --gt data/poses.txt --pred experiments/baseline/poses_pred.txt --delta 100
python -m evaluation.diagnostics --gt data/poses.txt --pred experiments/motion_09/poses_pred.txt --per-frame experiments/motion_09/per_frame.csv
python -m evaluation.trajectory_visualization --gt data/poses.txt --pred experiments/motion_09/poses_pred.txt --out experiments/motion_09/trajectory.png
python scripts/plot_pareto.py --runs experiments/*/metrics.json --out experiments/tradeoff.png

# 4) Git check
git status; git log --oneline -5
```

---

## Change Log

| Date | Version | Change |
|---|---|---|
| 2026-08-26 | 0.1.0 | Initial checklist mirroring `PROJECT_DEFINITION.md:1` v0.1.0 etc. Scaffolds 0 B. |
| 2026-08-27 | 0.2.0 | Expert upgrade: selective temporal check, adaptive `W`, ICP motion comp, saliency `ρ`, depth prior `λ`, YOLOv8/Fast-SCNN, SuperPoint, KITTI 09-10, DS-SLAM masks, hybrid `E`, gates G1-G5, ablations A1-A8, new modules `saliency.py`, `temporal_filter.py`, `motion_compensation.py`, `depth_prior.py`, `diagnostics.py`, `run_baselines.sh`. See `PROPOSAL_DELTA.md:1`. |
