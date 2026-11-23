"""Trajectory visualization (2D BEV / 3D Plotly & Matplotlib) and camera feature overlays.

Implements Phase 2.5.2 & FR-27 (docs/PROJECT_DEFINITION.md §5.1 & docs/TASK.md §2).

CLI Usage:
    python -m evaluation.trajectory_visualization --gt data/sequences/09.txt --pred experiments/baseline/poses_pred.txt --out experiments/baseline/trajectory.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from evaluation.ate import compute_ate

# Keypoint visualization status codes (Phase 2.5 & Phase 4)
KP_STATIC_INLIER = 0
KP_PARKED_CAR_RETAINED = 1
KP_DYNAMIC_REJECTED = 2
KP_MOTION_COMPENSATED = 3
KP_GEOMETRIC_OUTLIER = 4

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

# RGB color palette for keypoint status overlays (docs/TASK.md §2.5.2)
STATUS_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    KP_STATIC_INLIER: (46, 204, 113),        # Green: static RANSAC/BA inliers
    KP_PARKED_CAR_RETAINED: (241, 196, 15),  # Yellow: parked car keypoints retained (FR-14)
    KP_DYNAMIC_REJECTED: (231, 76, 60),      # Red: dynamic moving keypoints rejected (FR-15)
    KP_MOTION_COMPENSATED: (155, 89, 182),   # Purple: ICP motion-compensated points (FR-17)
    KP_GEOMETRIC_OUTLIER: (149, 165, 166),   # Gray: geometric RANSAC outliers
}

# Subtle Cityscapes RGB palette for alpha-blending static & dynamic semantic classes (Phase 3.6)
CITYSCAPES_PALETTE_RGB: dict[int, tuple[int, int, int]] = {
    0: (128, 64, 128),    # road
    1: (244, 35, 232),    # sidewalk
    2: (70, 70, 70),      # building
    3: (102, 102, 156),   # wall
    4: (190, 153, 153),   # fence
    5: (241, 196, 15),    # pole (highlighted yellow-gold as protected static anchor)
    6: (250, 170, 30),    # traffic light
    7: (220, 220, 0),     # traffic sign
    8: (107, 142, 35),    # vegetation
    9: (152, 251, 152),   # terrain
    10: (70, 130, 180),   # sky
    11: (220, 20, 60),    # person
    12: (255, 0, 0),      # rider
    13: (231, 76, 60),    # car
    14: (192, 57, 43),    # truck
    15: (230, 126, 34),   # bus
    16: (211, 84, 0),     # train
    17: (255, 82, 82),    # motorcycle
    18: (255, 107, 129),  # bicycle
}

DYNAMIC_OVERLAY_COLOR_RGB: tuple[int, int, int] = (231, 76, 60)  # Vivid red for dynamic mask M(x,y)


def blend_semantic_overlay(
    image_rgb: np.ndarray,
    semantic_labels: Optional[np.ndarray] = None,
    dynamic_mask: Optional[np.ndarray] = None,
    alpha: float = 0.35,
) -> np.ndarray:
    """Alpha-blend Cityscapes semantic classes and dynamic mask `M(x, y)` onto an RGB image (Phase 3.6).

    Args:
        image_rgb: `(H, W, 3)` uint8 RGB image.
        semantic_labels: Optional `(H, W)` uint8 Cityscapes trainId map (`255` = unlabeled).
        dynamic_mask: Optional `(H, W)` bool/uint8 dynamic mask `M(x, y)`.
        alpha: Blend opacity in `[0.0, 1.0]` (`default = 0.35`).

    Returns:
        `(H, W, 3)` uint8 RGB image with semantic alpha-blending applied.
    """
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0 or (semantic_labels is None and dynamic_mask is None):
        return image_rgb

    out = image_rgb.astype(np.float32)
    h, w = out.shape[:2]

    if semantic_labels is not None:
        lbl = np.asarray(semantic_labels)
        if lbl.shape == (h, w):
            color_layer = np.zeros((h, w, 3), dtype=np.float32)
            painted = np.zeros((h, w), dtype=bool)
            for cid, color in CITYSCAPES_PALETTE_RGB.items():
                sel = lbl == cid
                if np.any(sel):
                    color_layer[sel] = color
                    painted |= sel
            if np.any(painted):
                # Subtle tint for background/static classes so keypoints stay crisp
                bg_alpha = a * 0.65
                out[painted] = (1.0 - bg_alpha) * out[painted] + bg_alpha * color_layer[painted]

    if dynamic_mask is not None:
        dyn = np.asarray(dynamic_mask, dtype=bool)
        if dyn.shape == (h, w) and np.any(dyn):
            dyn_color = np.asarray(DYNAMIC_OVERLAY_COLOR_RGB, dtype=np.float32)
            out[dyn] = (1.0 - a) * out[dyn] + a * dyn_color

    result = np.clip(out, 0, 255).astype(np.uint8)

    # Draw crisp boundary contour around dynamic objects when OpenCV is available
    if cv2 is not None and dynamic_mask is not None:
        dyn_u8 = np.asarray(dynamic_mask, dtype=bool).astype(np.uint8) * 255
        if dyn_u8.shape == (h, w) and np.any(dyn_u8):
            contours, _ = cv2.findContours(dyn_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(result, contours, -1, (255, 60, 60), 1, lineType=cv2.LINE_AA)

    return result


def align_poses_for_plot(
    pred_poses: np.ndarray,
    gt_poses: Optional[np.ndarray] = None,
    align: str = "se3",
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract `(N, 3)` camera centers `(X, Y, Z)` with optional Umeyama alignment to GT.

    Args:
        pred_poses: `(N, 4, 4)` predicted `SE(3)` poses.
        gt_poses: Optional `(N, 4, 4)` ground-truth `SE(3)` poses.
        align: Alignment mode in `{"none", "se3", "sim3"}`.

    Returns:
        Tuple `(pred_xyz, gt_xyz)` where each is `(N, 3)` float64 array (or `gt_xyz` is `None`).
    """
    pred = np.asarray(pred_poses, dtype=np.float64)
    if len(pred) == 0:
        return np.empty((0, 3), dtype=np.float64), None

    pred_zeroed = np.einsum("ij,njk->nik", np.linalg.inv(pred[0]), pred)
    pred_xyz = pred_zeroed[:, :3, 3]

    if gt_poses is None or len(gt_poses) != len(pred_poses):
        return pred_xyz, None

    gt = np.asarray(gt_poses, dtype=np.float64)
    gt_zeroed = np.einsum("ij,njk->nik", np.linalg.inv(gt[0]), gt)
    gt_xyz = gt_zeroed[:, :3, 3]

    if len(pred) >= 3 and align.lower().strip() in ("se3", "sim3"):
        ate_res = compute_ate(gt_zeroed, pred_zeroed, align=align)
        pred_xyz = np.asarray(ate_res["aligned_positions"], dtype=np.float64)

    return pred_xyz, gt_xyz


def render_feature_overlay(
    image_left: np.ndarray,
    pts_2d_matched: np.ndarray,
    kp_status: np.ndarray,
    pts_2d_prev: Optional[np.ndarray] = None,
    show_trails: bool = True,
    semantic_labels: Optional[np.ndarray] = None,
    dynamic_mask: Optional[np.ndarray] = None,
    mask_alpha: float = 0.35,
) -> np.ndarray:
    """Render an RGB image with optional semantic mask alpha-blending, keypoints, and flow trails.

    Color legend:
        - Green: Static inlier (`KP_STATIC_INLIER`)
        - Gray: Geometric RANSAC outlier (`KP_GEOMETRIC_OUTLIER`)
        - Red tint + contour: Dynamic mask `M(x, y)` (Phase 3.6)

    Args:
        image_left: Input grayscale `(H, W)` or BGR/RGB `(H, W, 3)` uint8 image.
        pts_2d_matched: `(C, 2)` current frame keypoint coordinates `(u, v)`.
        kp_status: `(C,)` integer status codes for each matched keypoint.
        pts_2d_prev: Optional `(C, 2)` previous frame keypoint coordinates for flow trails.
        show_trails: Whether to draw 2-frame optical flow displacement lines.
        semantic_labels: Optional `(H, W)` uint8 Cityscapes trainId label map.
        dynamic_mask: Optional `(H, W)` bool/uint8 dynamic mask `M(x, y)`.
        mask_alpha: Alpha-blending opacity for semantic overlay (`default = 0.35`).

    Returns:
        `(H, W, 3)` uint8 RGB image suitable for Streamlit `st.image()` or saving.
    """
    arr = np.asarray(image_left, dtype=np.uint8)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = arr.copy()
    else:
        raise ValueError(f"Unsupported image shape {arr.shape}")

    # Phase 3.6: Alpha-blend semantic classes & dynamic mask underneath keypoints
    if semantic_labels is not None or dynamic_mask is not None:
        rgb = blend_semantic_overlay(
            rgb,
            semantic_labels=semantic_labels,
            dynamic_mask=dynamic_mask,
            alpha=mask_alpha,
        )

    h, w = rgb.shape[:2]
    pts_curr = np.asarray(pts_2d_matched, dtype=np.float64)
    status = np.asarray(kp_status, dtype=np.int32)
    if len(pts_curr) == 0:
        return rgb

    has_prev = show_trails and pts_2d_prev is not None and len(pts_2d_prev) == len(pts_curr)
    pts_prev = np.asarray(pts_2d_prev, dtype=np.float64) if has_prev else None

    if cv2 is not None:
        for i in range(len(pts_curr)):
            u_c, v_c = int(round(pts_curr[i, 0])), int(round(pts_curr[i, 1]))
            if not (0 <= u_c < w and 0 <= v_c < h):
                continue
            st_code = int(status[i]) if i < len(status) else KP_STATIC_INLIER
            color = STATUS_COLORS_RGB.get(st_code, (46, 204, 113))
            if pts_prev is not None:
                u_p, v_p = int(round(pts_prev[i, 0])), int(round(pts_prev[i, 1]))
                if 0 <= u_p < w and 0 <= v_p < h:
                    cv2.line(rgb, (u_p, v_p), (u_c, v_c), color, 1, lineType=cv2.LINE_AA)
            radius = 3 if st_code != KP_GEOMETRIC_OUTLIER else 2
            cv2.circle(rgb, (u_c, v_c), radius, color, -1, lineType=cv2.LINE_AA)
        return rgb

    for i in range(len(pts_curr)):
        u_c, v_c = int(round(pts_curr[i, 0])), int(round(pts_curr[i, 1]))
        if not (2 <= u_c < w - 2 and 2 <= v_c < h - 2):
            continue
        st_code = int(status[i]) if i < len(status) else KP_STATIC_INLIER
        color = STATUS_COLORS_RGB.get(st_code, (46, 204, 113))
        rgb[v_c - 1 : v_c + 2, u_c - 1 : u_c + 2] = color

    return rgb


def plot_trajectory_bev_matplotlib(
    pred_poses: np.ndarray,
    gt_poses: Optional[np.ndarray] = None,
    align: str = "se3",
    title: str = "Bird's-Eye View Trajectory (X-Z Plane)",
    out_path: Optional[Path] = None,
) -> Any:
    """Create a Matplotlib 2D Bird's-Eye View (`X-Z`) trajectory plot and optionally save to disk (`FR-27`)."""
    import matplotlib.pyplot as plt

    pred_xyz, gt_xyz = align_poses_for_plot(pred_poses, gt_poses, align=align)

    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=130)
    if gt_xyz is not None and len(gt_xyz) > 0:
        ax.plot(
            gt_xyz[:, 0],
            gt_xyz[:, 2],
            "--",
            color="#2c3e50",
            linewidth=2.0,
            label="Ground Truth (KITTI)",
        )
    if len(pred_xyz) > 0:
        ax.plot(
            pred_xyz[:, 0],
            pred_xyz[:, 2],
            "-",
            color="#e74c3c",
            linewidth=2.0,
            label=f"Estimated ({align.upper()})",
        )
        ax.scatter([pred_xyz[0, 0]], [pred_xyz[0, 2]], c="#27ae60", s=60, zorder=5, label="Start")
        ax.scatter([pred_xyz[-1, 0]], [pred_xyz[-1, 2]], c="#e74c3c", s=65, zorder=5, label="Current / End")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("X [m] (Lateral)", fontsize=10)
    ax.set_ylabel("Z [m] (Forward)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=150, bbox_inches="tight")

    return fig


def build_plotly_trajectory_2d(
    pred_poses: np.ndarray,
    gt_poses: Optional[np.ndarray] = None,
    align: str = "se3",
    method_label: str = "Estimated VO",
    extra_runs: Optional[Mapping[str, np.ndarray]] = None,
) -> Any:
    """Build an interactive Plotly 2D Bird's-Eye View (`X-Z`) figure for Streamlit (`app.py`)."""
    import plotly.graph_objects as go

    pred_xyz, gt_xyz = align_poses_for_plot(pred_poses, gt_poses, align=align)
    fig = go.Figure()

    if gt_xyz is not None and len(gt_xyz) > 0:
        fig.add_trace(
            go.Scatter(
                x=gt_xyz[:, 0],
                y=gt_xyz[:, 2],
                mode="lines",
                name="Ground Truth",
                line=dict(color="#95a5a6", width=2.5, dash="dash"),
            )
        )

    if len(pred_xyz) > 0:
        fig.add_trace(
            go.Scatter(
                x=pred_xyz[:, 0],
                y=pred_xyz[:, 2],
                mode="lines",
                name=method_label,
                line=dict(color="#00d2d3", width=3.0),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[pred_xyz[-1, 0]],
                y=[pred_xyz[-1, 2]],
                mode="markers",
                name="Camera Position",
                marker=dict(color="#ff6b6b", size=10, symbol="circle"),
            )
        )

    if extra_runs:
        palette = ["#feca57", "#ff9ff3", "#54a0ff", "#5f27cd", "#1dd1a1"]
        for idx, (run_name, run_poses) in enumerate(extra_runs.items()):
            r_xyz, _ = align_poses_for_plot(
                run_poses,
                gt_poses[: len(run_poses)] if gt_poses is not None and len(gt_poses) >= len(run_poses) else None,
                align=align,
            )
            if len(r_xyz) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=r_xyz[:, 0],
                        y=r_xyz[:, 2],
                        mode="lines",
                        name=run_name,
                        line=dict(color=palette[idx % len(palette)], width=2.2),
                    )
                )

    fig.update_layout(
        title=f"Bird's-Eye View Trajectory (X-Z, align={align.upper()})",
        xaxis_title="X [m]",
        yaxis_title="Z [m]",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        margin=dict(l=20, r=20, t=45, b=20),
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_plotly_trajectory_3d(
    pred_poses: np.ndarray,
    gt_poses: Optional[np.ndarray] = None,
    align: str = "se3",
    method_label: str = "Estimated VO",
) -> Any:
    """Build an interactive Plotly 3D (`X-Z-Y`) trajectory figure for Streamlit (`app.py`)."""
    import plotly.graph_objects as go

    pred_xyz, gt_xyz = align_poses_for_plot(pred_poses, gt_poses, align=align)
    fig = go.Figure()

    if gt_xyz is not None and len(gt_xyz) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=gt_xyz[:, 0],
                y=gt_xyz[:, 2],
                z=-gt_xyz[:, 1],
                mode="lines",
                name="Ground Truth",
                line=dict(color="#95a5a6", width=4, dash="dash"),
            )
        )

    if len(pred_xyz) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=pred_xyz[:, 0],
                y=pred_xyz[:, 2],
                z=-pred_xyz[:, 1],
                mode="lines",
                name=method_label,
                line=dict(color="#00d2d3", width=5),
            )
        )

    fig.update_layout(
        title="3D Camera Trajectory (X-Z-Elevation)",
        scene=dict(
            xaxis_title="X [m]",
            yaxis_title="Z [m] (Forward)",
            zaxis_title="Elevation -Y [m]",
            aspectmode="data",
        ),
        margin=dict(l=10, r=10, t=40, b=10),
        height=430,
    )
    return fig


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for `python -m evaluation.trajectory_visualization`."""
    parser = argparse.ArgumentParser(description="Plot 2D Bird's-Eye View trajectory (FR-27).")
    parser.add_argument("--gt", type=Path, required=False, default=None, help="Ground-truth poses file")
    parser.add_argument("--pred", type=Path, required=True, help="Predicted poses file")
    parser.add_argument("--align", type=str, default="se3", choices=("none", "se3", "sim3"))
    parser.add_argument("--out", type=Path, required=True, help="Output image path (.png/.pdf)")
    args = parser.parse_args(argv)

    from stereo_vo.dataset import load_kitti_poses

    pred_poses = load_kitti_poses(args.pred)
    gt_poses = load_kitti_poses(args.gt) if args.gt is not None and args.gt.exists() else None
    if gt_poses is not None and len(gt_poses) > len(pred_poses):
        gt_poses = gt_poses[: len(pred_poses)]

    fig = plot_trajectory_bev_matplotlib(
        pred_poses=pred_poses,
        gt_poses=gt_poses,
        align=args.align,
        out_path=args.out,
    )
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"[OK] Saved trajectory plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
