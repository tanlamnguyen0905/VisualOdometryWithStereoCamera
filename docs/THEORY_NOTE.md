# Theory Note — Visual Odometry, Stereo Geometry, and the Limits of Robust Loss

> **Companion doc:** [`PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) (system architecture, module map, config/CLI contracts, and KITTI 00–10 benchmark results).
> **Reading order:** §1 pinhole & stereo → §2 epipolar & PnP → §3 RANSAC → §4 BA → §5 robust loss → §6 why dynamic objects break robust loss → §7 references.
>
> **Core motivation:**
>
> > Classical VO assumes random, sparse outliers. Urban dynamic objects produce **clustered, systematic** outliers — an entire vehicle moves coherently. Robust losses (Huber / Tukey / Cauchy) and RANSAC treat them like noise and are *pulled off-centre*. That single observation motivates the semantic-aware stereo VO pipeline (temporal consistency check, soft-weighting, motion compensation, saliency sampling, and object-size depth prior).

---

## 1. Pinhole Camera and Stereo Geometry

### 1.1 Pinhole model

A 3D point in the camera frame `X = (X, Y, Z)ᵀ` projects to a pixel `x = (u, v)ᵀ` as

```
s [u v 1]ᵀ = K [I | 0] X
```

with the intrinsic matrix

```
        ┌ fx  s  cx ┐
K   =   │ 0  fy  cy │     (fx, fy focal in px, (cx, cy) principal point, s skew)
        └ 0   0   1 ┘
```

The KITTI calibration file (`data/sequences/<seq>/calib.txt`) provides one such `P` matrix per camera, e.g. `P0` (rectified left grayscale):

```
P = K · [I | 0]  for the reference cam
P' = K · [R | t] for the second cam, after rectification
```

We work on **rectified** images so that corresponding epipolar lines are horizontal (and at the same `v`) — see §2.3.

### 1.2 Stereo pair, disparity, depth

For a rectified stereo pair with baseline `B` and a match `(u_L, v) ↔ (u_R, v)` (same row), disparity is

```
d = u_L − u_R     ≥ 0   (positive for points in front)
```

Depth is recovered by similar triangles as

```
                f · B
        Z   =   ─────       with  f in px (from K), B in m, Z in m
                  d
```

This is the equation the project uses for every static 3D landmark produced by `stereo_vo/triangulation.py` (see `PROJECT_DEFINITION.md §2.1 & §2.3`). Two consequences worth memorising:

* **`Z ∝ 1/d`** — a 1-pixel disparity error at `d=2 px` is ≈ 100× worse than at `d=200 px`. Far-field features are noisier in depth (this is why the object-size depth prior in `PROJECT_DEFINITION.md §1`, `semantic_vo/depth_prior.py` helps long-range stability).
* **sub-pixel refinement matters** — KITTI uses a 5×5 SGBM cost and a sub-pixel parabolic fit; the per-pixel `σ_Z ≈ Z²/(f·B) · σ_d` sets the **information** the feature contributes to BA.

### 1.3 Linear triangulation (homogeneous DLT)

For a rectified stereo pair the classic homogeneous triangulation is

```
X*  =  argmin_X   ‖ x_L − π_L(X) ‖²  +  ‖ x_R − π_R(X) ‖²
```

solved either by linear DLT (`cv2.triangulatePoints`, SVD on a 4×4 design matrix built from `P` and `P'`) or by an Levenberg–Marquardt refinement of `X` minimising reprojection error. We use linear init + LM refine — the same recipe OpenCV's `triangulatePoints` recommends.

---

## 2. Epipolar Geometry and Pose Estimation

### 2.1 Essential and fundamental matrices

For two **calibrated** views related by `T = (R, t)`, the **essential matrix** is

```
E   =   [t]× · R          rank 2, 5 DoF (scale-free)
```

and enforces the epipolar constraint for normalised image points `y, y'`:

```
y'ᵀ E y   =   0
```

The **fundamental matrix** lifts that to raw pixel coordinates:

```
F   =   K'⁻ᵀ · E · K⁻¹           (E = K'ᵀ F K)
```

and gives the same constraint `x'ᵀ F x = 0` in pixels. `F` is the right object for uncalibrated pairs; we use `E` because KITTI ships with `K` (`P` matrices) and we work on normalised coordinates before PnP (see `PROJECT_DEFINITION.md §3.1`).

**SVD decomposition (canonical recipe — Hartley & Zisserman §9.6.2).** From `E = U Σ Vᵀ` and `W = [[0,−1,0],[1,0,0],[0,0,1]]`, one of the four possible `(R, t)` pairs is

```
R₁ = U W Vᵀ         R₂ = U Wᵀ Vᵀ
[t]× = U W Σ Uᵀ     or   U Wᵀ Σ Uᵀ
```

That gives four candidates `(±t, ±R)`. **Cheirality check** (positive depth in both cameras on a few correspondences) disambiguates to the correct one. Up to a global scale, `t` is unknown — stereo VO resolves that with the known baseline `B` from `calib.txt`.

### 2.2 Five-point and seven-point solvers

* **5-point (calibrated, monocular)** — exactly five correspondences determine `E` up to scale. Solved via the demélan–pitié polynomial (Hartley & Zisserman §11.6, Nistér 2004). Returns up to 10 real solutions; cheirality picks the right one. We do **not** use 5-point directly because we have stereo — but the *same idea* (minimal solver + RANSAC) underlies our protected static-class RANSAC initialization in `stereo_vo/pose_estimation.py` (`PROJECT_DEFINITION.md §2.1 & §2.3`).
* **7-point (uncalibrated)** — only seven correspondences determine `F`; linear system gives a 1-D family; pick `F` with `det F = 0`. Used for `cv2.findFundamentalMat` in the ORB baseline.

OpenCV's `cv2.findEssentialMat` wraps the 5-point solver (RANSAC or LMedS); `cv2.recoverPose` does the SVD + cheirality for us.

### 2.3 Rectification and the epipolar line

`cv2.stereoRectify` returns rotation `R₁, R₂` and projection `Q` that make every epipolar line horizontal and aligned across cameras. After rectification, the search range for stereo correspondence collapses to **one row** — the basis of SGBM (`stereo_vo/stereo_matching.py`).

### 2.4 PnP — Perspective-n-Points

Given 3D world points `Xᵢ` (from triangulation) and their 2D image observations `xᵢ` in a **new** view, solve for the camera pose `(R, t)` such that

```
sᵢ xᵢ   =   K [R | t] Xᵢ
```

is a non-linear least-squares in `SO(3) × ℝ³`. OpenCV offers several minimal solvers (`SOLVEPNP_ITERATIVE`, `SOLVEPNP_EPNP`, `SOLVEPNP_SQPNP`, …) plus the wrapped robust version:

```
cv2.solvePnPRansac(objectPoints, imagePoints, K, distCoeffs,
                   rvec, tvec, useExtrinsicGuess, iterationsCount,
                   reprojectionError, confidence,
                   inliers, flags)
```

* `reprojectionError` (default 8 px) — accept a sample if its inlier residual is below this threshold.
* `confidence` (default 0.99) — RANSAC stops when it has enough samples to be `≥ confidence` sure the best solution was seen.
* `inliers` — boolean mask of accepted correspondences; consumed downstream by `pose_estimation.py` and (later) by the soft-weighting stage in `semantic_vo/soft_weighting.py`.

The output `(rvec, tvec)` is the initial guess handed to the full BA refinement (§4).

> **Implementation note:** The pipeline uses `scipy.optimize.least_squares` with `method='trf'`, `loss='huber'`, and an analytic Jacobian (`stereo_vo/pose_estimation.py`), avoiding heavy C++ solver dependencies while keeping per-frame BA fast.

---

## 3. RANSAC — Random Sample Consensus

### 3.1 The classical algorithm

```
repeat N times:
    draw a minimal sample (5 for E / 4 for PnP)
    fit a hypothesis from the sample
    score: count inliers on the whole set (residual < τ)
keep the hypothesis with the most inliers
refit on its inlier set (LM)
```

`N = ⌈ log(1 − p) / log(1 − εⁿ) ⌉` where `p` is the desired confidence (e.g. 0.99), `ε` is the inlier ratio, `n` is the sample size. At 50% inlier ratio with `n=5`, `N ≈ 35`; at 10% inlier ratio it explodes to `≈ 46 000`. The runtime is governed by how *corrupted* the input is.

### 3.2 What RANSAC actually does — and does not

RANSAC **assumes outliers are i.i.d. uniform** (or, at least, that every random sample of `n` points is contaminated with the same outlier rate). It picks the *smallest consistent subset* and uses it as a hypothesis. The inlier set is then refined with LM.

It does **not**:

* distinguish *systematic* clusters from random noise;
* use prior information (object class, time of day, motion model);
* handle the case where an entire **rigid moving cluster** (a car) is geometrically self-consistent in itself (rigid-body motion) yet globally wrong relative to the static scene.

That third point is the core motivation of this pipeline: a moving car is, *internally*, a perfectly consistent rigid 3D object — RANSAC cannot tell it apart from a static building of the same shape. **Random sampling + thresholding is not enough** — see §6.

---

## 4. Bundle Adjustment and the Levenberg–Marquardt Step

### 4.1 What BA solves

After RANSAC gives `(R, t)` and an inlier set `S ⊂ {1..N}`, BA jointly refines **all** camera poses `T₁..T_k` and all landmark positions `Xⱼ` to minimise the total reprojection error

```
E(T, X)   =   Σ_{(i,j) ∈ S}   ρ( ‖ π(Tᵢ, Xⱼ) − xᵢⱼ ‖²_Σ )
```

where `π(T, X)` is the projection of `X` through pose `T` into camera `i`, `Σ` is the per-pixel covariance (often isotropic `σ²I`), and `ρ(·)` is a robust loss (next section). This is the workhorse used by every modern VO/SLAM system — ORB-SLAM, VINS-Mono, OKVIS, DSO — and our hybrid `E` in `PROJECT_DEFINITION.md §2.2` is just BA with a weighted, multi-term `ρ`.

### 4.2 Levenberg–Marquardt as IRLS on a quadratic surrogate

LM solves `min E(T, X)` by linearising the residuals around the current estimate `θ = (T, X)`:

```
eᵢ(θ + δ)   ≈   eᵢ(θ) + Jᵢ δ
```

and forming the damped normal equations

```
(Jᵀ J  +  λ I) δ   =   − Jᵀ e
```

where `J` stacks `Jᵢ = ∂eᵢ/∂θ`. Convergence is guaranteed in a neighbourhood of a local minimum; LM is the de-facto solver for SLAM because of its robustness on ill-conditioned Hessians (which dynamic-object outliers make worse — see §6).

### 4.3 Schur complement and the SLAM trick

In VO/SLAM the parameter vector is much larger than the camera dimension (3D landmarks dominate). We exploit the block sparsity of `Jᵀ J`:

```
[ U   W ] [δc]   [ vc ]
[ Wᵀ  V ] [δp] = [ vp ]       (c = cameras, p = points)
```

Eliminating `δp` via the Schur complement gives a dense camera-only system

```
(U − W V⁻¹ Wᵀ) δc   =   vc − W V⁻¹ vp
```

which is small (≈ 6 frames × 6 dof ≈ 36×36) and cheap to solve; the per-point update `δp = V⁻¹(vp − Wᵀ δc)` is then a series of independent 3×3 solves. **This is exactly how ORB-SLAM, OKVIS and g²o stay real-time**, and the structure to use when we add motion-compensation variables in `semantic_vo/motion_compensation.py`.

### 4.4 Marginalisation and sliding-window filter

For a frame-to-frame VO we keep a sliding window of the last `W` keyframes (`W = 5..10`). When the window slides, the oldest pose is **marginalised** (Schur-complemented out, keeping its Hessian contribution) rather than dropped, to preserve the information it contributed. This is how VINS-Fusion stays bounded in time without losing accuracy — and how the hybrid `E` in `PROJECT_DEFINITION.md §2.2` stays tractable when the compensated-object block grows.

---

## 5. Robust Loss Functions and Their (Hidden) Limits

### 5.1 What a robust loss is

A robust loss `ρ(s)` for squared residual `s = ‖e‖²` down-weights large `s` so a single bad match cannot dominate `E`. Equivalent — and what LM actually implements — is **Iteratively Reweighted Least Squares (IRLS)**: at step `k`, scale each residual by `√wᵢₖ` with

```
wᵢ   =   ρ'(sᵢ) / (2 √sᵢ)
```

and solve the standard normal equations on the reweighted problem. As `s → ∞`, `w → 0` and the residual contributes nothing. OpenCV's `cv2.solvePnPRansac` uses a hard cutoff; `scipy.optimize.least_squares` implements a continuum (see table below).

### 5.2 The standard losses (from `scipy.optimize.least_squares`)

| Loss key | `ρ(s)` | Behaviour | When to use |
|---|---|---|---|
| `linear` | `s` | none | ground-truth clean, never in the wild |
| `soft_l1` | `2 (√(1+s) − 1)` | smooth L1, often the right default | multi-modal residuals, 1–5% outliers |
| `huber` | `s ≤ 1 ? s : 2√s − 1` | quadratic in core, linear in tails | most SLAM front-ends |
| `cauchy` | `ln(1 + s)` | heavy tails, breaks at the wrong scale | **do not** use with bad `f_scale` |
| `arctan` | `arctan(s)` | bounded influence | when Cauchy is still too heavy |

(`f_scale` rescales the loss as `ρ_C(s) = C² · ρ(s / C²)`; pick it to the expected inlier residual noise — for KITTI reprojection error, `C ≈ 1.0 px²`.)

### 5.3 The influence-function view

A robust loss trades **efficiency at the centre** for **breakdown in the tails**. The classical efficiency at the mode (Gaussian) of the standard losses is:

| Loss | asymptotic relative efficiency |
|---|---|
| L² | 1.00 (baseline) |
| Huber | 0.95 |
| Cauchy | 0.85 |
| Tukey bisquare | 0.87 |

**Breakdown point** — the fraction of contaminated data at which the estimator goes arbitrarily wrong — is `1/n → 0` for L² and *approaches* 50% for Tukey bisquare. That is the *theoretical* upper bound for any M-estimator; it is what gives robust kernels their reputation.

### 5.4 Where every robust loss breaks

Every ρ in the table above treats every residual **individually and identically**. Two failure modes the project must own:

1. **Clustered systematic outliers.** A whole car (40–50% of features in dense urban, per `PROJECT_DEFINITION.md §1`) moves *coherently*. Internally, the cluster is self-consistent — small residuals under the (wrong) cluster hypothesis. So IRLS does not down-weight it. The estimator is pulled *off-centre*, translation biased in particular (`t_err ↑`).
2. **Coherent but rigid motion.** A second car moving parallel to the ego-camera satisfies the same essential-matrix equation as a static scene (any rigid motion is *some* `(R, t)`). With two moving cars, RANSAC might pick the car-cluster as the winning hypothesis.

Both failures are independent of the kernel choice. They are properties of the **outlier generating process**, not of the cost function.

That is the theoretical core of our semantic-aware pipeline: replace the implicit "i.i.d. outliers" assumption with an explicit, learned, *class-prior* one — and let geometry re-disambiguate (3-frame residual in `PROJECT_DEFINITION.md §1`, `semantic/temporal_filter.py`).

---

## 6. Why Dynamic Objects Break Robust Loss — and What Semantic-Aware VO Adds

### 6.1 The bias, quantitatively

For a 2-camera setup with inlier noise `σ`, fraction `1 − ε` of inliers on a static scene, and an outlier cluster of size `c` from a coherent rigid motion, the LM normal equations are dominated by the cluster's contribution when `c` exceeds the inlier count. Translation error scales as

```
‖ δt ‖   ∝   c · ‖v_cluster − v_static‖ / ( ε · N )
```

i.e. **biased in proportion to cluster fraction** `c/N`. With `c/N = 0.4` (typical urban), translation can drift by tens of percent over a sequence — the "trajectory drift" mentioned in `PROJECT_DEFINITION.md §1`.

Rotation is more robust than translation *only* because rotation constraints live in a tighter manifold (`SO(3)` vs `ℝ³`), and even that protection fails under a coherent rigid cluster.

### 6.2 Three properties classical robust losses do not have

* **Class & instance prior.** `cv2.solvePnPRansac` does not know what a car is. We use per-pixel class, confidence, and instance ID maps from real-time instance segmentation (**YOLOv8s-Seg**, `semantic/segmentation.py`), using the complement `~M` to protect Stage-1 static-anchor pose initialization.
* **Threshold-free $\chi^2_2$ temporal motion state.** Even with a perfect class prior, a parked car is *static*. Geometry decides via 2/3-frame Mahalanobis $\chi^2_2$ testing (`t-2..t`) combining trimmed static-inlier covariance, analytical stereo-ray disparity uncertainty, core/halo mask morphology, 2-D directional coherence $\kappa_j$, and inter-frame Bayesian Log-Odds (`semantic/temporal_filter.py`).
* **Decoupled per-object 6-DoF motion model.** When a rigid vehicle instance passes the dedicated ICP gate ($Z_{\text{med}} \le 28\text{ m}$), we fit `T_obj ∈ SE(3)` via core-preferential Kabsch/ICP and **warp it to pseudo-static** (`semantic_vo/motion_compensation.py`), turning dynamic features into useful BA constraints instead of discarding them.

### 6.3 The five semantic-aware levers, in theory

(`PROJECT_DEFINITION.md §1` — core components integrated across `M2 → M2b → M3`.)

| # | Lever | Theoretical role |
|---|---|---|
| 1 | **Threshold-free $\chi^2_2$ temporal check** | Re-classify every potentially-dynamic instance by **Mahalanobis motion + directional coherence + Log-Odds**, not class alone. Splits `Car = moving ∪ parked` without manual pixel thresholds. |
| 2 | **Soft-weighting in Motion-Only BA** | Replace binary inlier/outlier with `w_i ∈ [0,1]` from confidence and class LUT. Keeps gradient information at low-weight points; the Hessian stays better-conditioned than under hard drop. |
| 3 | **Decoupled 6-DoF motion compensation** ⭐ | Adds `Σ w_sem · ρ_Huber(‖ π(T_cam X_comp) − x ‖²)` on validated rigid vehicle clusters, **using** rather than discarding moving points. |
| 4 | **Saliency sampling** | Replace uniform ORB sampling by `ρ(x,y) = α(1 − P_dyn) + β‖∇I‖`. Forces uniform static coverage → better Hessian conditioning, especially on highway where a car ahead would otherwise dominate. |
| 5 | **Depth prior** | `λ ρ_Huber((Z − D_sem)²)` where `D_sem = f · W_obj / w_bbox` (car ≈ 1.8 m, truck ≈ 2.5 m, bus ≈ 2.6 m, person ≈ 0.6 m). Counteracts stereo `Z = fB/d` scale drift under occlusion. |

The common theoretical backbone: **class prior → confidence → weight or warp**. Robust losses are kept as a *fallback* on the residual of static points and as the `IRLS` re-weighting inside BA.

### 6.4 Motion-Only Hybrid BA objective (recap of `PROJECT_DEFINITION.md §2.2`)

```
E(T_{t<-t-1})  =
        Σ_{i ∈ static}            w_i · ρ_Huber(  ‖ e_reproj(i) ‖²  )
      + Σ_{j ∈ compensated}      w_sem(j) · ρ_Huber(  ‖ e_reproj(j) ‖²  )
      + λ  Σ_{k ∈ prior}         ρ_Huber( (Depth(k) − D_semantic(k))² )
```

with `ρ_Huber` from §5 and `w_i, w_sem` from class LUT (or `σ(c)` from confidence), optimizing the 6-DoF relative camera pose `T_{t<-t-1}` per frame against fixed frame-`(t-1)` stereo landmarks. If motion compensation is disabled the second term vanishes and we recover pure weighted Motion-Only BA.

---

## 7. References

**Primary literature**

* Hartley, R. & Zisserman, A. *Multiple View Geometry in Computer Vision*, 2nd ed., 2003 — §§9 (epipolar), 11 (5/7-pt solvers), 12 (triangulation), 18 (BA).
* Triggs, B., McLauchlan, P., Hartley, R. & Fitzgibbon, A. *Bundle Adjustment — A Modern Synthesis*, ICCV 2000 (the BA bible; the IRLS / robust-loss derivations in §5 trace back to §4 of this paper).
* Nistér, D. *An Efficient Solution to the Five-Point Relative Pose Problem*, PAMI 2004.
* Geiger, A., Lenz, P. & Urtasun, R. *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012.
* Sturm, J. *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012 — ATE / RPE definitions used in `PROJECT_DEFINITION.md §4`.

**Dynamic / semantic VO baselines**

* Bescós, B., Fácil, J. M., Civera, J. & Neira, J. *DynaSLAM: Tracking, Mapping and Inpainting in Dynamic Scenes*, RA-L 2018.
* Yu, C. et al. *DS-SLAM: A Semantic Visual SLAM towards Dynamic Environments*, IROS 2018.
* SaD-SLAM, DOT, DymSLAM — related dynamic SLAM literature.

**Tooling**

* `cv2.solvePnPRansac` — initial pose estimation in `stereo_vo/pose_estimation.py`.
* `scipy.optimize.least_squares(method='trf', loss='huber', f_scale=1.0)` — analytic-Jacobian Hybrid BA refinement in `stereo_vo/pose_estimation.py`.
* KITTI Odometry — sequences `00–10` with ground truth (see [`PROJECT_DEFINITION.md §5`](./PROJECT_DEFINITION.md)).

**Internal**

* [`docs/PROJECT_DEFINITION.md`](./PROJECT_DEFINITION.md) — system architecture, module map, config/CLI contracts, and KITTI `00–10` benchmark results.