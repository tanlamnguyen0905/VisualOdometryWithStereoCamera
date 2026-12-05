# Task Roadmap & Implementation Checklist — Semantic-Aware Robust Stereo Visual Odometry

> **Companion docs:** [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) (master specification, `FR-1..FR-31`, `NFR-1..7`, `IR-1..6`, and evaluation plan `§6`) · [`THEORY_NOTE.md`](./THEORY_NOTE.md) (mathematical derivations)  
> **Version:** 0.2.0 · **Maintainer:** Nguyen Lam Tan  
> **Conventions:** Priority `M` = Must (Minimum), `S` = Should (Target), `C` = Could (Stretch). Legend: `- [x]` done · `- [ ]` todo.

---

## 1. 16-Week Timeline & Milestones

| Week | Focus Area | Deliverable / Target Module | Spec / Gate Link | Status |
|---|---|---|---|---|
| **1** | Problem definition, `O1–O10`, `RQ1–RQ7` (systematic outlier framing) | [`PROJECT_DEFINITION.md §1–§2`](./PROJECT_DEFINITION.md) | — | `[x]` Done |
| **2** | Stereo geometry, PnP, RANSAC, BA & robust loss limits | [`THEORY_NOTE.md §1–§7`](./THEORY_NOTE.md) | — | `[x]` Done |
| **3** | Literature review: Dynamic/Semantic VO (`DS-SLAM`, `DynaSLAM`, `ORB-SLAM3`) | Related-work matrix & baseline selection | `PROJECT_DEFINITION.md §6.1` | `[x]` Done |
| **4** | Dataset loader (`KITTI 00–10`, focus `09–10`) & evaluation pipeline | `stereo_vo/dataset.py` + `evaluation/{ate,rpe,diagnostics}.py` | `FR-1..FR-3, FR-22..FR-26, G2` | `[x]` Done |
| **5** | Feature extraction (`SuperPoint`/`ORB`) + saliency sampler `ρ(x,y)` | `stereo_vo/{feature_extraction,saliency}.py` | `FR-4, FR-5` (#4) | `[x]` Done |
| **6** | Stereo matching, triangulation `Z=fB/d` & depth prior hook | `stereo_vo/{stereo_matching,triangulation}.py` (`FR-18` hook) | `FR-6, FR-7, FR-18` (#5) | `[x]` Done |
| **7** | Temporal matching & protected 5-point RANSAC pose estimation | `stereo_vo/{temporal_matching,pose_estimation}.py` | `FR-8, FR-9, FR-20` | `[x]` Done |
| **8** | End-to-end Baseline (`M1`) pipeline, evaluation & Streamlit Demo (`app.py`) | `stereo_vo/pipeline.py` + `evaluation/trajectory_visualization.py` + `app.py` | `FR-22..FR-27, G1` | `[x]` Done |
| **9** | Real-time segmentation (`YOLOv8-Seg`/`Fast-SCNN`), mask & confidence skip | `semantic/{segmentation,dynamic_mask}.py` | `FR-10..FR-13, NFR-2` | `[x]` Done |
| **10** | 3-frame temporal consistency check + selective hard filter (`M2`) | `semantic/temporal_filter.py` + `semantic_vo/hard_filter.py` | `FR-14, FR-15, G1` (#1) | `[x]` Done |
| **11** | Adaptive soft-weighting `W` (`M2b`) + Hybrid BA objective `E` | `semantic_vo/soft_weighting.py` + `pose_estimation.py` | `FR-16, FR-21` (#2) | `[x]` Done |
| **12** | Per-object 6-DoF ICP motion compensation (`M3`, stretch/breakthrough) | `semantic_vo/motion_compensation.py` | `FR-17` (#3 ⭐) | `[x]` Done |
| **13** | Full system integration (`M1, M2-mask, M2, M2b, M3`) on KITTI `09–10` | `experiments/*` + `scripts/run_baselines.sh` | `G3, G5` | `[x]` Done |
| **14** | Mandatory ablations (`A1–A8`), Hessian/inlier diagnostics & Pareto plots | `evaluation/{diagnostics,trajectory_visualization}.py` | `FR-26, FR-27, G4` | `[x]` Done |
| **15** | Latency/confidence-skip verification & 3-seed reproducibility pass | `metrics.json` (`mean ± std`), `run.log` | `FR-31, NFR-1..NFR-7` | `[ ]` Todo |
| **16** | Final report, slides & demo (ICRA / IROS / IEEE T-RO framing) | Final submission (`D10`) | All gates `G1–G5` | `[ ]` Todo |

---

## 2. Implementation Checklist by Phase (`FR-1..FR-31`)

> Full acceptance criteria and module signatures are specified in [`PROJECT_DEFINITION.md §4.2 & §5`](./PROJECT_DEFINITION.md).

### Phase 0 — Project Setup, Hygiene & Documentation
- [x] **0.1 (`M`):** Consolidate `docs/` into 3 non-overlapping documents: [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md), [`THEORY_NOTE.md`](./THEORY_NOTE.md), and [`TASK.md`](./TASK.md).
- [x] **0.2 (`M`, `DR-5`):** `.gitignore` covers `__pycache__/`, `data/`, `datasets/`, `data/masks/`, `checkpoints/`, `weights/`, `*.pth`, `experiments/*/`.
- [x] **0.3 (`M`, `DR-5`):** Verify `data/sequences/` (`00..21` and `00.txt..10.txt`) is gitignored and not tracked (`git status --ignored`).
- [x] **0.4 (`M`):** Pin dependencies in [`requirements.txt`](../requirements.txt) (`torch`, `torchvision`, `ultralytics`, `opencv-python`, `numpy`, `scipy`, `matplotlib`, `PyYAML`, `pytest`, plus notes for `open3d` & `kornia`).
- [x] **0.5 (`M`, `IR-1, IR-5`):** Canonical CLI [`main.py`](../main.py) validates sequence layout (`data/sequences/<seq>` and `<seq>.txt`), `calib.txt` (`P0/P1`), and `--dry-run`.
- [x] **0.6 (`M`, `NFR-3`):** Import smoke test passes (`python -c "import stereo_vo; import semantic; import semantic_vo; import evaluation"`).
- [x] **0.7 (`S`):** Write root [`README.md`](../README.md) with overview, documentation map, and quick-start commands.
- [x] **0.8 (`M`, `NFR-5`):** Enforce `Args/Returns` docstrings across all implemented modules and document `∂e/∂v_obj` Jacobian block.

### Phase 1 — Data Ingestion & Calibration (`FR-1..FR-3`, `DR-1..DR-7`)
- [x] **1.1 (`M`, `FR-1`):** Implement stereo sequence loader (`image_0/*.png`, `image_1/*.png`) ordered by `times.txt` in `stereo_vo/dataset.py`.
- [x] **1.2 (`M`, `FR-2`):** Implement `calib.txt` parser exposing `K, f, cx, cy, B` (`B = (P0[0,3]-P1[0,3])/f ≈ 0.537 m`) in `stereo_vo/dataset.py`.
- [x] **1.3 (`M`, `FR-3`):** Implement ground-truth pose parser (`data/sequences/<seq>.txt` → `N` `4×4` `SE(3)` matrices, `T_0 = I`) and `save_kitti_poses` (`FR-22`) in `stereo_vo/dataset.py`.
- [x] **1.4 (`M`):** Add fail-fast length assertion `len(image_0) == len(image_1) == len(poses) == len(times)` and unit tests in `tests/test_data.py`.

### Phase 2 — Stereo VO Baseline, Saliency & Protected Init (`FR-4..FR-9`)
- [x] **2.1 (`M`, `FR-4`):** Implement `stereo_vo/feature_extraction.py` supporting `SuperPoint` (primary) and `ORB`/`SIFT` fallback via YAML config.
- [x] **2.2 (`M`, `FR-5`):** Create `stereo_vo/saliency.py` implementing `ρ(x,y) = α(1 - P_dyn) + β‖∇I‖` weighted NMS (`≥30%` static spatial variance gain on highway).
- [x] **2.3 (`M`, `FR-6`):** Implement `stereo_vo/stereo_matching.py` (masked/saliency-aware left↔right matching, epipolar/disparity check, ratio `0.75`).
- [x] **2.4 (`M`, `FR-7`):** Implement `stereo_vo/triangulation.py` (`Z = fB/d`, range filter `0 < Z ≤ 80 m`, `d ≥ 1 px`, and hook for depth prior `FR-18`).
- [x] **2.5 (`M`, `FR-8`):** Implement `stereo_vo/temporal_matching.py` (`left(t)↔left(t+1)` matching with `P_dyn`-averaged velocity gate).
- [x] **2.6 (`M`, `FR-9`):** Implement `stereo_vo/pose_estimation.py` with protected 5-point RANSAC init on `{Road, Building, Pole}`, `solvePnPRansac`, and Hybrid BA `refine_hybrid_ba` (`FR-20, FR-21`).
- [x] **2.7 (`S`):** Add unit tests in `tests/test_stereo_vo.py`.

### Phase 2.5 — End-to-End Baseline Pipeline, Evaluation & Streamlit Demo (`FR-22..FR-27`, `IR-1..IR-3`, `G1`)
> **Mục tiêu:** Hoàn thiện trọn vẹn một đường ống Stereo VO cơ bản (`M1` — `stereo_vo`), bao gồm thực thi đầu-cuối, chấm điểm đánh giá (`ATE`, `RPE`, `Diagnostics`), trực quan hóa quỹ đạo, và ứng dụng **Streamlit Demo (`app.py`)** trước khi tích hợp sâu nhánh Semantic VO.
- [x] **2.5.1 (`M`, `FR-19, FR-25, IR-3`):** Xây dựng lõi Pipeline Engine `stereo_vo/pipeline.py` (`StereoVOPipeline`, `FrameResult`) hỗ trợ cả 2 chế độ:
  - Generator streaming từng frame (`step()`) phục vụ hiển thị thời gian thực trên Streamlit.
  - Batch execution (`run()`) kết nối trực tiếp vào CLI [`main.py`](../main.py) để xuất `poses_pred.txt`, `metrics.json`, `per_frame.csv`, và `config.yaml`.
- [x] **2.5.2 (`M`, `FR-27`):** Xây dựng module trực quan hóa `evaluation/trajectory_visualization.py`:
  - Vẽ quỹ đạo 2D Bird's Eye View (X-Z) & 3D tương tác so sánh Ground Truth vs. Estimated Trajectory.
  - Hàm vẽ overlay keypoints theo trạng thái (🟢 Static Inlier, 🟡 Parked Car Retained, 🔴 Dynamic Rejected, 🟣 Motion Compensated) lên ảnh camera trái.
- [x] **2.5.3 (`M`):** Xây dựng ứng dụng **Streamlit Interactive Demo** [`app.py`](../app.py) (cập nhật `streamlit`, `plotly`, `pandas` trong [`requirements.txt`](../requirements.txt)):
  - **Sidebar Controls:** Chọn sequence KITTI (`00..10`), chọn khoảng frame (`start_frame`, `max_frames`), chọn chế độ Pipeline (`Stereo VO Baseline M1` mặc định, sẵn sàng mở rộng sang `Semantic VO M2-mask / M2 / M2b / M3`), tinh chỉnh nhanh tham số (`ORB`/`SuperPoint`, `nfeatures`, ngưỡng RANSAC), và nút điều khiển `Run / Pause / Reset`.
  - **Live Dashboard (Tab 1):** Hiển thị Metric Cards thời gian thực (`ATE RMSE [m]`, `RPE Drift [%]`, `Active Inliers`, `FPS`), khung hình Stereo Left kèm Feature Tracking overlay, bản đồ quỹ đạo 2D/3D cập nhật trực tiếp, và biểu đồ số lượng Inlier / Reprojection error theo frame.
  - **Benchmark & Ablation Comparison (Tab 2):** Đọc và vẽ đè quỹ đạo/bảng chỉ số của nhiều lần chạy (`experiments/*/poses_pred.txt` & `metrics.json`) để đối chiếu trực quan.
- [x] **2.5.4 (`M`, `G1`):** Kiểm thử đầu-cuối pipeline cơ bản `M1` (`configs/baseline.yaml`) trên KITTI sequences (`00`, `04`, `09` — lưu tại `experiments/m1_baseline_seq*`) qua cả CLI [`main.py`](../main.py) và giao diện `streamlit run app.py` + viết unit test `tests/test_pipeline.py` (22/22 pytest passed).

### Phase 3 — Real-Time Semantic Segmentation & Mask (`FR-10..FR-13`)
- [x] **3.0 (`M`):** Xây dựng chương trình kiểm thử độc lập [`test_yolov8seg_kiti.py`](../test_yolov8seg_kiti.py) chạy **YOLOv8-Seg Cityscapes** ([`YOLOv8_Cityscapes.pt`](../YOLOv8_Cityscapes.pt)) trên KITTI Sequence `01`, lọc dynamic classes (`car, truck, bus, motorcycle, bicycle, person`), xuất binary mask, dashboard overlay và video demo (`experiments/test_cityscapes_seq01/`).
- [x] **3.1 (`M`, `FR-10`):** Implement `semantic/segmentation.py` (`SemanticSegmenter`) loading pretrained **YOLOv8-Seg** (`H×W` uint8 Cityscapes trainId label + float32 confidence `c ∈ [0,1]` + instance map). COCO→Cityscapes mapping for dynamic classes; non-dynamic pixels = `255` (YOLOv8/COCO has no `road/building/pole`).
- [x] **3.2 (`M`, `FR-11`):** Implement `semantic/dynamic_mask.py` (`build_mask(seg, conf, cfg) -> (M, C, P_dyn)`, dilation `r`, `sample_at`, `mask_ratio`) for `D = {person, car, truck, bus, motorcycle, bicycle}`.
- [x] **3.3 (`S`, `FR-12`):** Add `--offline` precomputation mode (`python -m semantic.segmentation --seq data/sequences/09 --offline`) saving `data/masks/<seq>/<frame>.npz` + `.png` preview; cache hits bypass inference.
- [x] **3.4 (`M`, `FR-13, NFR-2, NFR-7`):** Masks rasterized at original resolution + cache shape assertion; confidence/latency frame-skip guard (`mean(C[M==1]) < τ_conf` or, when `enforce_latency_budget: true`, `t_seg > latency_budget_ms`) → `skipped=True`, zero masks (geometric fallback). Measured on KITTI 09 (GPU, after warmup): **mean 19.6 ms, p95 30.2 ms** (< 40 ms).
- [x] **3.5 (`S`):** Add unit tests in `tests/test_semantic.py` (13 mock-model tests + 1 real YOLOv8 integration test via `RUN_YOLO_TESTS=1`; full suite 36/36 passed).
- [x] **3.6 (`M`):** Tích hợp `SemanticSegmenter` và lớp phủ Semantic Mask alpha-blending vào `stereo_vo/pipeline.py` và bảng điều khiển Streamlit `app.py` (kích hoạt trực tiếp `FR-9` Protected RANSAC Init trên `{Road, Building, Pole}`, `FR-5` Saliency Sampling, `FR-8` Velocity Gate và telemetry `t_seg_ms` / `mask_ratio`).

### Phase 4 — Selective Semantic Stage & Hybrid BA (`FR-14..FR-21`, Order: `1 → 2 → 4 → 5 → 3`)
- [x] **4.1 (`M`, `FR-14` — Direction #1):** Create `semantic/temporal_filter.py` computing 3-frame reprojection residual `e_reproj` over `t-2..t` (`> τ_motion` → *Moving*, else *Static*; instance median voting keeps parked cars 100%).
- [x] **4.2 (`M`, `FR-15`):** Implement `semantic_vo/hard_filter.py` supporting selective mode (`M==1 && is_moving`, `M2`) and blind mode (`M==1`, `M2-mask`) with dilation `r`.
- [x] **4.3 (`S`, `FR-16` — Direction #2):** Implement `semantic_vo/soft_weighting.py` building diagonal `W` (`sigmoid` or class LUT) for weighted BA (`M2b`).
- [x] **4.4 (`C`, `FR-18` — Direction #5):** Create `semantic_vo/depth_prior.py` adding object-size regulariser `λ‖Depth - D_sem‖²` (`car≈1.8m, person≈1.7m`).
- [x] **4.5 (`C`, `FR-17` — Direction #3 ⭐):** Create `semantic_vo/motion_compensation.py` estimating per-instance 6-DoF `T_obj` via ICP (`Car/Truck/Bus` only) and warping `X_comp = T_obj⁻¹ · X_dyn`.
- [x] **4.6 (`M`, `FR-19..FR-21, CR-6`):** Integrate full Hybrid BA objective `E` (`PROJECT_DEFINITION.md §4.4`) inside `stereo_vo/pose_estimation.py` (`refine_hybrid_ba`) with Huber loss, Hessian conditioning diagnostics, and backward-compatible fallbacks.
- [x] **4.7 (`S`):** Add unit & integration tests in `tests/test_semantic_vo.py` (`FR-14..FR-18` & `M2-mask / M2 / M2b / M3 / --no-compensation` tests passed).
- [x] **4.8 (`M`):** Kết nối đầy đủ các chế độ `M2-mask`, `M2`, `M2b`, `M3` vào `stereo_vo/pipeline.py` và bật tùy chọn chuyển đổi trực tiếp giữa `stereo_vo` và `semantic_vo` trên Streamlit `app.py`.

### Phase 5 — Evaluation, Diagnostics & Orchestration (`FR-22..FR-31`, `IR-1..IR-6`)
- [x] **5.1 (`M`, `FR-22, FR-23`):** Implement `evaluation/ate.py` (`SE(3)` / `Sim(3)` Umeyama alignment, validated against `evo_ape` within `±1%`).
- [x] **5.2 (`M`, `FR-24`):** Implement `evaluation/rpe.py` (unaligned KITTI `t_err [%]` and `r_err [deg/100m]` over `100..800 m` segments).
- [x] **5.3 (`M`, `FR-25`):** Log per-frame runtime breakdown (`t_feat, t_seg, t_match, t_tri, t_pose, t_ba, t_total, FPS`) and `skip_ratio`.
- [x] **5.4 (`S`, `FR-26`):** Create `evaluation/diagnostics.py` computing `inlier_gain, hessian_cond, scale_drift, mask_ratio, moving_ratio, parked_kept, failure_rate`.
- [x] **5.5a (`S`, `FR-27`):** Create `evaluation/trajectory_visualization.py` (2D BEV Matplotlib `trajectory.png`, interactive 2D/3D Plotly, and feature overlay).
- [x] **5.5b (`S`, `FR-27`):** Create `scripts/plot_pareto.py` (`error_curve.png`, `tradeoff.png`, `hessian.png`).
- [x] **5.6 (`M`, `FR-28, FR-29`):** Create 5 core YAML configs in `configs/`: `baseline.yaml` (`M1`), `hard_temporal.yaml` (`M2`), `mask_only.yaml` (`M2-mask`), `soft_weight.yaml` (`M2b`), `motion_comp.yaml` (`M3`) + schema validator in `main.py` & `tests/test_configs.py`.
- [x] **5.7 (`M`, `IR-6`):** Create `scripts/run_baselines.sh` (+ Windows PowerShell `scripts/run_baselines.ps1`) to automate `M1 / M2-mask / M2 / M2b / M3` runs.
- [x] **5.8 (`S`):** Add tests in `tests/test_evaluation.py` and `tests/test_configs.py`.

---

## 3. Experiments, Ablations (`A1–A8`) & Acceptance Gates (`G1–G5`)

> Detailed definitions in [`PROJECT_DEFINITION.md §6`](./PROJECT_DEFINITION.md).

### Acceptance Gates (`G1–G5`)
- [x] **G1a (Minimum — Baseline Runs):** `M1` (`baseline.yaml`) completes on KITTI sequences (`00, 04, 09`) producing valid `poses_pred.txt`, `per_frame.csv`, and `metrics.json`.
- [x] **G1b (Minimum — Selective Semantic Runs):** Selective `M2` (`hard_temporal.yaml`) completes on KITTI sequence `09` producing valid `poses_pred.txt` and retains 100% of static parked cars (verified in `tests/test_semantic_vo.py`).
- [x] **G2 (Minimum — Metrics):** `evaluation/{ate,rpe,diagnostics}.py` output valid metrics (no NaN), match `evo_ape ±1%`, and compute `hessian_cond`.
- [x] **G3 (Target — Comparison):** Table 1 (`PROJECT_DEFINITION.md §6.5`) filled on **KITTI `09` (full 1591) & `10` (full 1201)** + control (`00`, `0:500`) comparing `M1, M2-mask, M2, M2b, M3` + `tradeoff.png` (logged in `report.md §6`).
- [x] **G4 (Target/Stretch — Analysis):** Mandatory ablations `A1, A2, A3` + saliency `A6` + depth prior `A7` + `A8` (`M3-no-ICP`) + fair ORB-controlled comparison completed (logged in `report.md §7`).
- [ ] **G5 (Stretch — Breakthrough):** `M3` (or `M2b`) achieves `inlier_gain > 20%` and `r_err` reduction `≥ 15%` (or improved `hessian_cond`) vs `M2-mask` across 3 seeds (`mean ± std`).

### Mandatory Ablations (`A1–A8`)
- [x] **A1 (`M`):** Class set `D = {car}` vs `{car,person}` vs 6-class + protected `{road,building,pole}` (`RQ2`, `experiments/g4_ablations_seq09/a1_*`).
- [x] **A2 (`M`):** Mask dilation radius `r = 0, 1, 2` px (`RQ2`, `experiments/g4_ablations_seq09/a2_*`).
- [x] **A3 (`M`):** Thresholds `τ_motion = 1.5, 3.0, 5.0` px & `τ_conf = 0.2, 0.5` (`RQ2, RQ5`, `experiments/g4_ablations_seq09/a3_*`).
- [ ] **A4 (`S`):** Soft-weighting `α = 0.5, 0.8, 1.0` & `w_moving_car = 0.2, 0.3, 0.5` (`RQ3, RQ5`).
- [ ] **A5 (`S`):** Detector & budget `SuperPoint` vs `ORB`, `nfeatures = 1000, 2000, 4000` (`RQ5`).
- [x] **A6 (`S`):** Saliency weights `(α, β) = (1,0), (0.7,0.3), (0.5,0.5)` (`RQ6, hessian_cond`, `experiments/g4_ablations_seq09/a6_*`).
- [x] **A7 (`S`):** Depth prior weight `λ = 0, 0.01, 0.1, 1.0` (`RQ7, scale_drift`, `experiments/g4_ablations_seq09/a7_*`).
- [x] **A8 (`C`):** Motion compensation `M3` vs `M3-no-ICP` (`--no-compensation`) (`RQ4`, `report.md §3 & §7.1`).

---

## 4. Git Workflow Conventions & Quick Commands

### 4.1 Git / GitHub Hygiene (`NFR-6`, `CR-5`)
* **Branches:** Use `<type>/<description>-kebab-case` (`feat/`, `fix/`, `docs/`, `refactor/`, `test/`).
* **Commits:** Conventional commits `<type>(<scope>): <imperative summary>` (`≤50` chars, lowercase); one logical change per commit.
* **Safety:** Never commit datasets (`data/`), model weights (`*.pth`, `*.pt`), or `.env` secrets; never `git push --force` on `main`/`master`.

### 4.2 Quick Reference Commands

```powershell
# 1) Setup & Smoke Test
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --config configs/baseline.yaml --seq data/sequences/09 --dry-run

# 2) Launch Interactive Streamlit Demo (Phase 2.5)
streamlit run app.py

# 3) Run Methods Under Test (M1, M2, M2-mask, M2b, M3) on KITTI 09 via CLI
python main.py --config configs/baseline.yaml --seq data/sequences/09 --out experiments/baseline
python main.py --config configs/hard_temporal.yaml --seq data/sequences/09 --out experiments/hard_temporal
python main.py --config configs/mask_only.yaml --seq data/sequences/09 --out experiments/mask_only
python main.py --config configs/soft_weight.yaml --seq data/sequences/09 --out experiments/soft
python main.py --config configs/motion_comp.yaml --seq data/sequences/09 --out experiments/motion_09

# 4) Evaluate ATE, RPE, Diagnostics & Visualizations
python -m evaluation.ate --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --align se3
python -m evaluation.rpe --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --delta 100
python -m evaluation.diagnostics --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --per-frame experiments/motion_09/per_frame.csv
python -m evaluation.trajectory_visualization --gt data/sequences/09.txt --pred experiments/motion_09/poses_pred.txt --out experiments/motion_09/trajectory.png
python scripts/plot_pareto.py --runs experiments/*/metrics.json --out experiments/tradeoff.png
```
