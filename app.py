"""Interactive Streamlit dashboard for Instance-Aware Semantic Stereo Visual Odometry.

Supports live playback across all five pipeline presets (`M1`, `M2-mask`, `M2`, `M2b`, `M3`),
per-instance/motion mask overlays, interactive 2-D/3-D trajectory maps, real-time ATE/RPE/Hessian
telemetry, and multi-run benchmark comparison (`docs/PROJECT_DEFINITION.md §2–§5`).

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from evaluation.ate import compute_ate
from evaluation.diagnostics import summarize_diagnostics
from evaluation.rpe import compute_rpe
from evaluation.trajectory_visualization import (
    build_plotly_trajectory_2d,
    build_plotly_trajectory_3d,
    render_feature_overlay,
)
from main import load_config
from stereo_vo.dataset import KittiStereoSequence, load_kitti_poses, save_kitti_poses
from stereo_vo.pipeline import StereoVOPipeline

PIPELINE_PRESETS: dict[str, tuple[str, str]] = {
    "M1 — Stereo VO Baseline (Geometric)": (
        "configs/baseline.yaml",
        "Geometric Stereo VO Baseline: ORB + PnP RANSAC + Motion-Only Huber BA.",
    ),
    "M2-mask — Blind Dynamic Mask (DS-SLAM / DynaSLAM Replay)": (
        "configs/mask_only.yaml",
        "Blind deletion of all M(x,y)==1 dynamic pixels (cars, pedestrians) regardless of motion state.",
    ),
    "M2 — Selective Temporal Hard Filter (Unified Chi²-2 + Log-Odds)": (
        "configs/hard_temporal.yaml",
        "Threshold-free Chi²-2 (95%) + Stereo Ray Covariance + Core/Halo Morphology + Log-Odds (keeps parked cars).",
    ),
    "M2b — Adaptive Soft-Weighting in BA (Diagonal W)": (
        "configs/soft_weight.yaml",
        "Preserves feature count with continuous semantic-confidence weights W in Motion-Only Hybrid BA.",
    ),
    "M3 — Full Hybrid (Soft-W + Decoupled 6-DoF ICP + Depth Prior)": (
        "configs/motion_comp.yaml",
        "Dual-gate 6-DoF ICP motion compensation + object-size depth prior + soft-weighted Motion-Only Hybrid BA.",
    ),
}


def discover_kitti_sequences(data_root: Path = Path("data/sequences")) -> list[str]:
    """Scan `data/sequences` for valid KITTI stereo folders (`00..21`)."""
    if not data_root.exists():
        return []
    seqs = []
    for p in sorted(data_root.iterdir()):
        if p.is_dir() and (p / "image_0").is_dir() and (p / "image_1").is_dir():
            seqs.append(p.name)
    return seqs


@st.cache_resource(show_spinner=False)
def get_cached_sequence(seq_path_str: str) -> KittiStereoSequence:
    """Load and cache `KittiStereoSequence` metadata and calibration."""
    return KittiStereoSequence(Path(seq_path_str))


@st.cache_resource(show_spinner="Đang nạp mô hình Semantic Segmentation (YOLOv8s-Seg)...")
def get_cached_segmenter(model_name: str, offline_dir_str: str | None) -> Any:
    """Load and cache `SemanticSegmenter` so weights are only loaded once per session."""
    from semantic.segmentation import SemanticSegmenter

    seg = SemanticSegmenter(
        {"semantic": {"model": model_name}},
        offline_dir=Path(offline_dir_str) if offline_dir_str else None,
    )
    seg._ensure_model()
    seg.warmup()
    return seg


def poses_to_kitti_string(poses: np.ndarray) -> str:
    """Serialize `(N, 4, 4)` poses into KITTI 12-float-per-line string for download."""
    buf = io.StringIO()
    for T in poses:
        row = T[:3, :4].reshape(12)
        buf.write(" ".join(f"{v:.6e}" for v in row) + "\n")
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Stereo VO Baseline Dashboard",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🚗 Semantic-Aware Stereo Visual Odometry — Interactive Demo")
    st.caption(
        "KITTI Odometry Benchmark · YOLOv8s-Seg Semantic Segmentation + Evaluation (`ATE`, `RPE`, `Hessian`) & Live Visualization"
    )

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Cấu Hình Pipeline & Dataset")

        available_seqs = discover_kitti_sequences(Path("data/sequences"))
        if not available_seqs:
            st.error("Không tìm thấy dữ liệu trong `data/sequences/`. Hãy kiểm tra đường dẫn dataset.")
            return

        default_seq_idx = available_seqs.index("09") if "09" in available_seqs else 0
        selected_seq_name = st.selectbox(
            "1. Chọn KITTI Sequence",
            options=available_seqs,
            index=default_seq_idx,
            help="Sequences 00..10 có Ground Truth poses (.txt) để chấm ATE/RPE.",
        )
        seq_dir = Path("data/sequences") / selected_seq_name
        sequence = get_cached_sequence(str(seq_dir))
        total_frames = len(sequence)
        has_gt = sequence.poses_gt is not None

        st.info(
            f"**Sequence `{selected_seq_name}`**: `{total_frames}` frames · "
            f"Baseline `B = {sequence.calib.baseline:.3f} m` · `f = {sequence.calib.f:.1f} px` · "
            f"GT: `{'Có' if has_gt else 'Không'}`"
        )

        selected_preset_label = st.selectbox(
            "2. Chọn Chế Độ Pipeline",
            options=list(PIPELINE_PRESETS.keys()),
            index=0,
        )
        config_rel_path, preset_desc = PIPELINE_PRESETS[selected_preset_label]
        base_cfg = load_config(Path(config_rel_path))
        sem_mode_active = bool(base_cfg.get("semantic", {}).get("enabled", False))
        st.caption(f"ℹ️ *{preset_desc}* (`{config_rel_path}`)")

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            start_frame = int(
                st.number_input(
                    "Start Frame",
                    min_value=0,
                    max_value=max(0, total_frames - 5),
                    value=0,
                    step=10,
                )
            )
        with col_s2:
            max_possible = total_frames - start_frame
            num_frames = int(
                st.number_input(
                    "Số Frames chạy",
                    min_value=5,
                    max_value=max_possible,
                    value=min(80, max_possible),
                    step=25,
                )
            )
        end_frame = start_frame + num_frames

        with st.expander("🔧 Tinh chỉnh tham số (Hyperparameters)", expanded=False):
            det_default = str(base_cfg.get("feature", {}).get("type", "orb"))
            det_options = ["orb", "superpoint", "sift"]
            det_type = st.selectbox(
                "Feature Detector",
                options=det_options,
                index=det_options.index(det_default) if det_default in det_options else 0,
            )
            nfeatures = st.slider(
                "Số đặc trưng tối đa (nfeatures)",
                min_value=500,
                max_value=4000,
                value=int(base_cfg.get("feature", {}).get("nfeatures", 1500)),
                step=250,
            )
            reproj_thresh = st.slider(
                "Ngưỡng RANSAC Reprojection (px)",
                min_value=1.0,
                max_value=5.0,
                value=float(base_cfg.get("ransac", {}).get("reproj_thresh", 2.0)),
                step=0.5,
            )
            align_mode = st.selectbox(
                "Chế độ căn chỉnh quỹ đạo (ATE Align)",
                options=["se3", "sim3", "none"],
                index=0,
            )
            sem_conf_thresh = float(base_cfg.get("semantic", {}).get("threshold", 0.5))
            sem_dilation = int(base_cfg.get("semantic", {}).get("dilation", 1))
            sem_tau_motion = float(base_cfg.get("semantic", {}).get("tau_motion", 2.5))
            use_chi2_unified = bool(base_cfg.get("semantic", {}).get("relative_motion", False))
            soft_weight_alpha = float(base_cfg.get("soft_weight", {}).get("alpha", 0.8))
            icp_iters = int(base_cfg.get("motion_comp", {}).get("icp_iters", 15))
            depth_prior_lambda = float(base_cfg.get("depth_prior", {}).get("lambda", 0.0))
            saliency_toggle = bool(base_cfg.get("saliency", {}).get("enabled", False))
            if sem_mode_active:
                st.divider()
                st.markdown("**Tham số Semantic & Temporal Filter**")
                sem_conf_thresh = st.slider(
                    "Ngưỡng Confidence (YOLOv8s-Seg)",
                    min_value=0.1,
                    max_value=0.9,
                    value=float(base_cfg.get("semantic", {}).get("threshold", 0.5)),
                    step=0.05,
                )
                sem_dilation = st.slider(
                    "Mask Dilation Radius (px)",
                    min_value=0,
                    max_value=5,
                    value=int(base_cfg.get("semantic", {}).get("dilation", 1)),
                    step=1,
                )
                base_sem_mode = str(base_cfg.get("semantic", {}).get("mode", ""))
                if base_sem_mode in ("hard_temporal", "soft_weight", "motion_comp"):
                    use_chi2_unified = st.checkbox(
                        "Kiểm định thống kê Chi²-2 không ngưỡng tĩnh (Gói 1 + Gói 2)",
                        value=bool(base_cfg.get("semantic", {}).get("relative_motion", True)),
                    )
                    if not use_chi2_unified:
                        sem_tau_motion = st.slider(
                            "Ngưỡng 3-frame Residual cố định τ_motion (px)",
                            min_value=0.5,
                            max_value=8.0,
                            value=float(base_cfg.get("semantic", {}).get("tau_motion", 2.5)),
                            step=0.5,
                        )
                if base_sem_mode in ("soft_weight", "motion_comp"):
                    soft_weight_alpha = st.slider(
                        "Hệ số Soft-Weighting α",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(base_cfg.get("soft_weight", {}).get("alpha", 0.8)),
                        step=0.1,
                    )
                if base_sem_mode == "motion_comp":
                    icp_iters = st.slider(
                        "Số vòng lặp 6-DoF ICP",
                        min_value=5,
                        max_value=30,
                        value=int(base_cfg.get("motion_comp", {}).get("icp_iters", 15)),
                        step=5,
                    )
                    depth_prior_lambda = st.slider(
                        "Trọng số Depth Prior λ",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(base_cfg.get("depth_prior", {}).get("lambda", 0.1)),
                        step=0.05,
                    )
                saliency_toggle = st.checkbox(
                    "Bật Semantic Saliency Sampling",
                    value=bool(base_cfg.get("saliency", {}).get("enabled", False)),
                )

        show_trails = st.checkbox("Hiển thị vệt Optical Flow", value=True)
        show_semantic_mask = False
        mask_alpha = 0.35
        mask_overlay_mode = "instance"
        use_offline_cache = False
        if sem_mode_active:
            show_semantic_mask = st.checkbox("Hiển thị lớp phủ Semantic/Instance Mask", value=True)
            if show_semantic_mask:
                overlay_mode_labels = {
                    "Theo từng Instance (mỗi xe 1 màu)": "instance",
                    "Theo trạng thái (Đỏ: Đang chạy | Vàng: Xe đỗ)": "motion",
                    "Dynamic Mask gốc (Đỏ đồng nhất)": "dynamic",
                }
                selected_overlay_label = st.selectbox(
                    "Chế độ tô màu Mask",
                    list(overlay_mode_labels.keys()),
                    index=0,
                )
                mask_overlay_mode = overlay_mode_labels[selected_overlay_label]
                mask_alpha = st.slider("Độ mờ Mask (α)", 0.05, 0.80, 0.35, 0.05)
            cache_seq_dir = Path("data/masks") / selected_seq_name
            has_cache = cache_seq_dir.is_dir() and any(cache_seq_dir.glob("*.npz"))
            use_offline_cache = st.checkbox(
                f"Dùng Offline Mask Cache (`data/masks/{selected_seq_name}`)",
                value=has_cache,
                disabled=not has_cache,
                help="Tạo cache bằng: python -m semantic.segmentation --seq data/sequences/<seq> --offline",
            )
        ui_refresh_every = st.slider(
            "Cập nhật giao diện mỗi N frame",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            help="Giảm tần suất vẽ overlay & gửi ảnh qua WebSocket giúp tăng tốc rõ rệt khi chạy live.",
        )
        save_to_disk = st.checkbox("Lưu kết quả vào `experiments/`", value=True)

        run_clicked = st.button("🚀 Chạy Pipeline", type="primary", width="stretch")

    # Prepare session state storage
    if "last_run" not in st.session_state:
        st.session_state["last_run"] = None

    tab_live, tab_bench = st.tabs(
        ["🎥 Tab 1: Live VO Pipeline & Telemetry", "📊 Tab 2: So Sánh Kết Quả (Benchmark)"]
    )

    with tab_live:
        # Top metric cards
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        card_ate = m_col1.empty()
        card_rpe = m_col2.empty()
        card_inliers = m_col3.empty()
        card_hess = m_col4.empty()
        card_fps = m_col5.empty()

        prog_bar = st.empty()

        # Visual panels: Left = Camera Feed + Features, Right = 2D / 3D Trajectory
        vis_left, vis_right = st.columns([1.15, 1.0])
        with vis_left:
            st.subheader("📷 Stereo Camera Left & Feature Tracking")
            cam_placeholder = st.empty()
            st.markdown(
                "**Chú giải:** "
                "🟢 `Static Inlier` · 🟡 `Parked Car Retained` · 🔴 `Dynamic Rejected` · "
                "⚪ `RANSAC Outlier`"
            )
        with vis_right:
            st.subheader("🗺️ Bản Đồ Quỹ Đạo (Ground Truth vs. Estimated)")
            traj_tab_2d, traj_tab_3d = st.tabs(["2D Bird's-Eye View (X-Z)", "3D Interactive Map"])
            with traj_tab_2d:
                plot_2d_placeholder = st.empty()
            with traj_tab_3d:
                plot_3d_placeholder = st.empty()

        st.divider()
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.subheader("📈 Số lượng Inliers & Stereo Landmarks theo Frame")
            inlier_chart_placeholder = st.empty()
        with chart_col2:
            st.subheader("⏱️ Thời gian xử lý từng bước (ms / frame)")
            runtime_chart_placeholder = st.empty()

        download_placeholder = st.empty()

        # ---------------------------------------------------------------------
        # Execute pipeline streaming when user clicks Run
        # ---------------------------------------------------------------------
        if run_clicked:
            cfg_run = copy.deepcopy(load_config(Path(config_rel_path)))
            cfg_run.setdefault("feature", {})["type"] = det_type
            cfg_run["feature"]["nfeatures"] = int(nfeatures)
            cfg_run.setdefault("ransac", {})["reproj_thresh"] = float(reproj_thresh)
            cfg_run.setdefault("evaluation", {})["align"] = align_mode

            cached_segmenter = None
            offline_dir_arg: Path | None = None
            if sem_mode_active:
                cfg_run.setdefault("semantic", {})["threshold"] = float(sem_conf_thresh)
                cfg_run["semantic"]["dilation"] = int(sem_dilation)
                cfg_run["semantic"]["relative_motion"] = bool(use_chi2_unified)
                if not use_chi2_unified:
                    cfg_run["semantic"]["coherence_enabled"] = False
                    cfg_run["semantic"]["log_odds_enabled"] = False
                    cfg_run["semantic"]["vote_erosion"] = 0
                    cfg_run["semantic"]["moving_dilation"] = 0
                    cfg_run.setdefault("motion_comp", {})["decouple_icp_gate"] = False
                cfg_run["semantic"]["tau_motion"] = float(sem_tau_motion)
                cfg_run.setdefault("soft_weight", {})["alpha"] = float(soft_weight_alpha)
                cfg_run.setdefault("motion_comp", {})["icp_iters"] = int(icp_iters)
                cfg_run.setdefault("depth_prior", {})["lambda"] = float(depth_prior_lambda)
                cfg_run["depth_prior"]["enabled"] = bool(depth_prior_lambda > 0.0)
                cfg_run.setdefault("saliency", {})["enabled"] = bool(saliency_toggle)
                offline_dir_arg = Path("data/masks") / selected_seq_name if use_offline_cache else None
                model_name = str(cfg_run["semantic"].get("model", "yolov8s-seg.pt"))
                cached_segmenter = get_cached_segmenter(
                    model_name,
                    str(offline_dir_arg) if offline_dir_arg is not None else None,
                )
                # Sync runtime threshold/tau_conf onto the cached segmenter instance
                cached_segmenter.threshold = float(sem_conf_thresh)

            pipeline = StereoVOPipeline(
                sequence=sequence,
                cfg=cfg_run,
                start_frame=start_frame,
                end_frame=end_frame,
                offline_masks_dir=offline_dir_arg,
                segmenter=cached_segmenter,
            )

            poses_pred_list: list[np.ndarray] = []
            poses_gt_list: list[np.ndarray] = []
            records: list[dict[str, Any]] = []
            last_overlay_rgb: np.ndarray | None = None

            for step_i, frame_res in enumerate(pipeline.step(live_ate_interval=int(ui_refresh_every))):
                poses_pred_list.append(frame_res.pose_pred)
                if frame_res.pose_gt is not None:
                    poses_gt_list.append(frame_res.pose_gt)

                records.append(
                    {
                        "frame_idx": frame_res.frame_idx,
                        "timestamp": frame_res.timestamp,
                        "num_features": frame_res.num_features,
                        "num_stereo": frame_res.num_stereo,
                        "num_temporal": frame_res.num_temporal,
                        "inliers": frame_res.num_inliers,
                        "hessian_cond": frame_res.hessian_cond,
                        "mean_reproj_error": frame_res.mean_reproj_error,
                        "ate_rmse_so_far": frame_res.ate_rmse_so_far,
                        "rpe_step_m": frame_res.rpe_step_m,
                        "mask_ratio": frame_res.mask_ratio,
                        "moving_ratio": frame_res.moving_ratio,
                        "parked_kept": frame_res.parked_kept,
                        "num_dynamic_rejected": frame_res.num_dynamic_rejected,
                        "num_compensated": frame_res.num_compensated,
                        "w_mean": frame_res.w_mean,
                        "num_parked_retained": frame_res.num_parked_retained,
                        "semantic_skipped": frame_res.semantic_skipped,
                        "protected_init_used": frame_res.protected_init_used,
                        "t_feat_ms": frame_res.runtime_ms.get("t_feat", 0.0),
                        "t_seg_ms": frame_res.runtime_ms.get("t_seg", 0.0),
                        "t_match_ms": frame_res.runtime_ms.get("t_match", 0.0),
                        "t_tri_ms": frame_res.runtime_ms.get("t_tri", 0.0),
                        "t_pose_ms": frame_res.runtime_ms.get("t_pose", 0.0),
                        "t_ba_ms": frame_res.runtime_ms.get("t_ba", 0.0),
                        "t_total_ms": frame_res.runtime_ms.get("t_total", 0.0),
                        "fps": frame_res.runtime_ms.get("fps", 0.0),
                    }
                )

                should_refresh_ui = (
                    step_i == 0
                    or ((step_i + 1) % int(ui_refresh_every) == 0)
                    or ((step_i + 1) == num_frames)
                )
                if should_refresh_ui:
                    frac = float(step_i + 1) / float(num_frames)
                    prog_bar.progress(
                        frac,
                        text=f"Đang xử lý Frame `{frame_res.frame_idx}` ({step_i + 1}/{num_frames}) ...",
                    )

                    card_ate.metric(
                        "ATE RMSE (m)",
                        f"{frame_res.ate_rmse_so_far:.3f} m" if has_gt else "N/A (No GT)",
                    )
                    card_rpe.metric(
                        "RPE Step Error (m)",
                        f"{frame_res.rpe_step_m:.4f} m" if has_gt else "N/A",
                    )
                    card_inliers.metric(
                        "Active Inliers",
                        f"{frame_res.num_inliers} / {frame_res.num_temporal}",
                    )
                    card_hess.metric(
                        "Hessian Cond",
                        f"{frame_res.hessian_cond:.1e}",
                    )
                    card_fps.metric(
                        "Tốc độ (FPS)",
                        f"{frame_res.runtime_ms.get('fps', 0.0):.1f} FPS",
                    )

                    last_overlay_rgb = render_feature_overlay(
                        image_left=frame_res.image_left,
                        pts_2d_matched=frame_res.pts_2d_matched,
                        kp_status=frame_res.kp_status,
                        pts_2d_prev=frame_res.pts_2d_prev_matched,
                        show_trails=show_trails,
                        semantic_labels=frame_res.semantic_labels if show_semantic_mask else None,
                        dynamic_mask=frame_res.dynamic_mask if show_semantic_mask else None,
                        mask_alpha=mask_alpha,
                        instance_ids=frame_res.instance_ids if show_semantic_mask else None,
                        moving_mask=frame_res.moving_mask if show_semantic_mask else None,
                        parked_mask=frame_res.parked_mask if show_semantic_mask else None,
                        overlay_mode=mask_overlay_mode,
                    )
                    cap = (
                        f"Frame {frame_res.frame_idx} · Inliers: {frame_res.num_inliers} · "
                        f"Reproj Err: {frame_res.mean_reproj_error:.2f} px"
                    )
                    if sem_mode_active:
                        seg_tag = "SKIPPED" if frame_res.semantic_skipped else f"Mask: {frame_res.mask_ratio * 100:.1f}%"
                        prot_tag = "✓" if frame_res.protected_init_used else "—"
                        cap += (
                            f" · {seg_tag} · DynDrop: {frame_res.num_dynamic_rejected} · "
                            f"ParkedKept: {frame_res.num_parked_retained} · "
                            f"t_seg: {frame_res.runtime_ms.get('t_seg', 0.0):.1f} ms · Protected: {prot_tag}"
                        )
                    cam_placeholder.image(
                        last_overlay_rgb,
                        caption=cap,
                        width="stretch",
                    )

                if (step_i + 1) % 5 == 0 or (step_i + 1) == num_frames:
                    p_arr = np.asarray(poses_pred_list, dtype=np.float64)
                    g_arr = np.asarray(poses_gt_list, dtype=np.float64) if len(poses_gt_list) == len(p_arr) else None
                    fig_2d = build_plotly_trajectory_2d(
                        pred_poses=p_arr,
                        gt_poses=g_arr,
                        align=align_mode,
                        method_label=cfg_run.get("method", "M1_baseline"),
                    )
                    plot_2d_placeholder.plotly_chart(fig_2d, width="stretch")

            # Finalize full metrics & 3D plot
            poses_pred_arr = np.asarray(poses_pred_list, dtype=np.float64)
            poses_gt_arr = (
                np.asarray(poses_gt_list, dtype=np.float64)
                if len(poses_gt_list) == len(poses_pred_list)
                else None
            )

            ate_summary: dict[str, Any] = {}
            rpe_summary: dict[str, Any] = {}
            diag_summary: dict[str, Any] = {}
            if poses_gt_arr is not None and len(poses_pred_arr) >= 3:
                ate_raw = compute_ate(poses_gt_arr, poses_pred_arr, align=align_mode)
                ate_summary = {
                    k: v for k, v in ate_raw.items() if k not in ("per_frame_errors", "aligned_positions")
                }
                rpe_raw = compute_rpe(poses_gt_arr, poses_pred_arr)
                rpe_summary = {
                    k: v for k, v in rpe_raw.items() if k not in ("per_frame_trans", "per_frame_rot")
                }
                diag_summary = summarize_diagnostics(poses_gt_arr, poses_pred_arr, records)

                card_ate.metric("ATE RMSE (m)", f"{ate_summary['rmse']:.3f} m")
                card_rpe.metric("KITTI Drift t_err (%)", f"{rpe_summary['t_err']:.2f} %")

            fig_3d = build_plotly_trajectory_3d(
                pred_poses=poses_pred_arr,
                gt_poses=poses_gt_arr,
                align=align_mode,
                method_label=cfg_run.get("method", "M1_baseline"),
            )
            plot_3d_placeholder.plotly_chart(fig_3d, width="stretch")

            df_rec = pd.DataFrame(records).set_index("frame_idx")
            inlier_chart_placeholder.line_chart(df_rec[["num_stereo", "num_temporal", "inliers"]])
            rt_cols = ["t_feat_ms", "t_seg_ms", "t_match_ms", "t_tri_ms", "t_pose_ms", "t_ba_ms"]
            runtime_chart_placeholder.area_chart(df_rec[[c for c in rt_cols if c in df_rec.columns]])

            metrics_bundle = {
                "method": cfg_run.get("method", "M1_baseline"),
                "sequence": selected_seq_name,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "ate": ate_summary,
                "rpe": rpe_summary,
                "diagnostics": diag_summary,
                "runtime": {
                    "mean_fps": float(df_rec["fps"].mean()),
                    "mean_total_ms": float(df_rec["t_total_ms"].mean()),
                    "mean_seg_ms": float(df_rec["t_seg_ms"].mean()),
                },
            }

            if save_to_disk:
                method_slug = str(cfg_run.get("method", "m1_baseline")).lower()
                out_dir = Path("experiments") / f"{method_slug}_seq{selected_seq_name}"
                out_dir.mkdir(parents=True, exist_ok=True)
                save_kitti_poses(poses_pred_arr, out_dir / "poses_pred.txt")
                (out_dir / "metrics.json").write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")
                df_rec.reset_index().to_csv(out_dir / "per_frame.csv", index=False)
                st.success(f"✅ Đã lưu kết quả thực nghiệm vào `{out_dir}`")

            st.session_state["last_run"] = {
                "poses_pred": poses_pred_arr,
                "poses_gt": poses_gt_arr,
                "records_df": df_rec,
                "metrics": metrics_bundle,
                "last_overlay_rgb": last_overlay_rgb,
                "align_mode": align_mode,
            }

        elif st.session_state["last_run"] is not None:
            saved = st.session_state["last_run"]
            m_b = saved["metrics"]
            df_rec = saved["records_df"]
            ate_s = m_b.get("ate", {})
            rpe_s = m_b.get("rpe", {})

            card_ate.metric("ATE RMSE (m)", f"{ate_s.get('rmse', 0.0):.3f} m" if ate_s else "N/A")
            card_rpe.metric("KITTI Drift t_err (%)", f"{rpe_s.get('t_err', 0.0):.2f} %" if rpe_s else "N/A")
            card_inliers.metric("Mean Inliers", f"{df_rec['inliers'].mean():.1f}")
            card_hess.metric("Median Hessian Cond", f"{df_rec['hessian_cond'].median():.1e}")
            card_fps.metric("Mean FPS", f"{m_b['runtime']['mean_fps']:.1f} FPS")

            if saved["last_overlay_rgb"] is not None:
                cam_placeholder.image(saved["last_overlay_rgb"], width="stretch")

            plot_2d_placeholder.plotly_chart(
                build_plotly_trajectory_2d(
                    saved["poses_pred"],
                    saved["poses_gt"],
                    align=saved["align_mode"],
                    method_label=m_b["method"],
                ),
                width="stretch",
            )
            plot_3d_placeholder.plotly_chart(
                build_plotly_trajectory_3d(
                    saved["poses_pred"],
                    saved["poses_gt"],
                    align=saved["align_mode"],
                    method_label=m_b["method"],
                ),
                width="stretch",
            )
            inlier_chart_placeholder.line_chart(df_rec[["num_stereo", "num_temporal", "inliers"]])
            rt_cols = ["t_feat_ms", "t_seg_ms", "t_match_ms", "t_tri_ms", "t_pose_ms", "t_ba_ms"]
            runtime_chart_placeholder.area_chart(df_rec[[c for c in rt_cols if c in df_rec.columns]])

        if st.session_state["last_run"] is not None:
            saved = st.session_state["last_run"]
            dl1, dl2, dl3 = download_placeholder.columns(3)
            dl1.download_button(
                "📥 Tải `poses_pred.txt` (KITTI format)",
                data=poses_to_kitti_string(saved["poses_pred"]),
                file_name="poses_pred.txt",
                mime="text/plain",
                width="stretch",
            )
            dl2.download_button(
                "📥 Tải `metrics.json`",
                data=json.dumps(saved["metrics"], indent=2),
                file_name="metrics.json",
                mime="application/json",
                width="stretch",
            )
            dl3.download_button(
                "📥 Tải `per_frame.csv`",
                data=saved["records_df"].reset_index().to_csv(index=False),
                file_name="per_frame.csv",
                mime="text/csv",
                width="stretch",
            )

    # -------------------------------------------------------------------------
    # Tab 2: Multi-Run Benchmark Comparison
    # -------------------------------------------------------------------------
    with tab_bench:
        st.subheader("📊 So Sánh Các Lần Thực Nghiệm (`experiments/*`)")
        exp_root = Path("experiments")
        run_dirs = (
            [d for d in sorted(exp_root.iterdir()) if d.is_dir() and (d / "metrics.json").exists()]
            if exp_root.exists()
            else []
        )

        if not run_dirs:
            st.info(
                "Chưa có kết quả lưu trong `experiments/`. Hãy tích chọn **Lưu kết quả vào `experiments/`** "
                "và bấm **🚀 Chạy Pipeline** ở Tab 1 để lưu và đối chiếu quỹ đạo."
            )
        else:
            rows = []
            loaded_trajs: dict[str, np.ndarray] = {}
            for d in run_dirs:
                try:
                    m_data = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                    rows.append(
                        {
                            "Run Folder": d.name,
                            "Method": m_data.get("method", d.name),
                            "Frames": m_data.get("num_frames", m_data.get("end_frame", 0) - m_data.get("start_frame", 0)),
                            "ATE RMSE [m]": round(float(m_data.get("ate", {}).get("rmse", 0.0)), 4),
                            "RPE t_err [%]": round(float(m_data.get("rpe", {}).get("t_err", 0.0)), 3),
                            "RPE r_err [deg/100m]": round(float(m_data.get("rpe", {}).get("r_err", 0.0)), 4),
                            "Scale Drift": round(float(m_data.get("diagnostics", {}).get("scale_drift", 0.0)), 4),
                            "Mean Inliers": round(float(m_data.get("diagnostics", {}).get("mean_inliers", 0.0)), 1),
                            "Mean FPS": round(float(m_data.get("runtime", {}).get("mean_fps", 0.0)), 1),
                        }
                    )
                    if (d / "poses_pred.txt").exists():
                        loaded_trajs[d.name] = load_kitti_poses(d / "poses_pred.txt")
                except Exception:
                    continue

            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            if loaded_trajs:
                selected_runs = st.multiselect(
                    "Chọn các lần chạy để vẽ đè quỹ đạo (Trajectory Overlay):",
                    options=list(loaded_trajs.keys()),
                    default=list(loaded_trajs.keys())[:4],
                )
                if selected_runs:
                    first_key = selected_runs[0]
                    primary_poses = loaded_trajs[first_key]
                    extra = {k: loaded_trajs[k] for k in selected_runs[1:]}
                    gt_bench = (
                        sequence.poses_gt[: len(primary_poses)]
                        if sequence.poses_gt is not None and len(sequence.poses_gt) >= len(primary_poses)
                        else None
                    )
                    fig_comp = build_plotly_trajectory_2d(
                        pred_poses=primary_poses,
                        gt_poses=gt_bench,
                        align=align_mode,
                        method_label=first_key,
                        extra_runs=extra,
                    )
                    st.plotly_chart(fig_comp, width="stretch")


if __name__ == "__main__":
    main()
