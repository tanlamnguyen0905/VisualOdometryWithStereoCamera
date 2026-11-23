#!/usr/bin/env python3
"""
Test YOLOv8-Seg on KITTI Sequence 01 with Dynamic Class Filtering.

Filters detections exclusively to:
['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'person']

Author: Nguyen Lam Tan
Project: Semantic-Aware Robust Stereo Visual Odometry
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Disable ultralytics telemetry and online checks for immediate offline execution
os.environ["YOLO_OFFLINE"] = "True"
os.environ["YOLO_VERBOSE"] = "False"

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Default target classes for dynamic objects in urban/highway driving
TARGET_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle", "person"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test YOLOv8-Seg on KITTI Sequence 01 with dynamic class filtering."
    )
    parser.add_argument(
        "--seq-dir",
        type=str,
        default="data/sequences/01",
        help="Path to KITTI sequence folder (e.g. data/sequences/01)",
    )
    parser.add_argument(
        "--camera",
        type=str,
        choices=["image_0", "image_1", "image_2", "image_3"],
        default="image_0",
        help="Camera folder to use (default: image_0, grayscale left)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="YOLOv8_Cityscapes.pt",
        help="YOLOv8 segmentation model checkpoint (default: YOLOv8_Cityscapes.pt)",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=",".join(TARGET_CLASSES),
        help="Comma-separated class names to detect (default: car,truck,bus,motorcycle,bicycle,person)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="NMS IoU threshold (default: 0.5)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Start frame index (default: 0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum frames to process (-1 for all, default: 100)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/test_yolov8seg_seq01",
        help="Directory to save output results (default: experiments/test_yolov8seg_seq01)",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        default=True,
        help="Save annotated frames to output-dir (default: True)",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        default=True,
        help="Save binary dynamic masks to output-dir/masks (default: True)",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        default=True,
        help="Export MP4 video of annotated sequence (default: True)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="Show live OpenCV preview window (press Q to exit, Space to pause)",
    )
    parser.add_argument(
        "--no-show",
        dest="show",
        action="store_false",
        help="Disable live OpenCV preview window",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Computation device ('cpu', '0', 'cuda') (default: auto)",
    )
    return parser.parse_args()


def get_image_files(seq_dir: Path, camera: str):
    """Find and sort image files in the specified camera folder."""
    cam_dir = seq_dir / camera
    if not cam_dir.exists():
        # Fallback search if path is directly the image directory
        if (seq_dir / "image_2").exists():
            cam_dir = seq_dir / "image_2"
        elif (seq_dir / "image_0").exists():
            cam_dir = seq_dir / "image_0"
        else:
            raise FileNotFoundError(f"Cannot find camera folder '{camera}' in {seq_dir}")

    images = sorted(list(cam_dir.glob("*.png")) + list(cam_dir.glob("*.jpg")))
    if not images:
        raise ValueError(f"No images found in {cam_dir}")
    return images, cam_dir


def create_dynamic_mask(result, height: int, width: int):
    """
    Extract pixel-accurate binary mask M(x, y) in {0, 255}
    for detected dynamic objects using polygon contours.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if result.masks is not None and len(result.masks.xy) > 0:
        for poly in result.masks.xy:
            if len(poly) >= 3:
                cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    return mask


def create_dashboard_frame(orig_bgr, annotated_bgr, binary_mask, info_text: list):
    """
    Stack annotated image and binary mask with an informative status overlay.
    """
    h, w = orig_bgr.shape[:2]

    # Convert single-channel binary mask to 3-channel (color-coded cyan/red for visibility)
    mask_colored = np.zeros((h, w, 3), dtype=np.uint8)
    mask_colored[binary_mask > 0] = (0, 0, 255)  # Red for dynamic regions

    # Blend mask with original image for intuitive inspection
    mask_blended = cv2.addWeighted(orig_bgr, 0.6, mask_colored, 0.4, 0)

    # Top: annotated frame, Bottom: blended dynamic mask
    dashboard = np.vstack([annotated_bgr, mask_blended])

    # Top overlay bar for info text
    bar_height = 40 + len(info_text) * 22
    overlay = dashboard.copy()
    cv2.rectangle(overlay, (10, 10), (w - 10, bar_height), (20, 20, 20), -1)
    dashboard = cv2.addWeighted(dashboard, 0.3, overlay, 0.7, 0)

    for i, line in enumerate(info_text):
        y = 32 + i * 22
        cv2.putText(
            dashboard,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255) if i == 0 else (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    # Label on bottom half
    cv2.putText(
        dashboard,
        "Dynamic Mask M(x,y) Overlay (Red = Filtered Dynamic Pixels)",
        (20, h + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    return dashboard


def main():
    args = parse_args()
    seq_path = Path(args.seq_dir)
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mask_out_path = out_path / "masks"
    vis_out_path = out_path / "visualizations"
    if args.save_masks:
        mask_out_path.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        vis_out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" YOLOv8-Seg on KITTI Sequence 01 (Dynamic Class Filtering)")
    print("=" * 70)
    print(f"[*] Sequence directory: {seq_path}")
    print(f"[*] Camera            : {args.camera}")
    print(f"[*] Output directory  : {out_path}")

    # Determine device
    if args.device:
        device = args.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[*] Compute device    : {device}")

    # Load image list
    image_files, cam_dir = get_image_files(seq_path, args.camera)
    total_available = len(image_files)
    print(f"[*] Found {total_available} images in {cam_dir}")

    start_idx = max(0, args.start_frame)
    if args.max_frames > 0:
        end_idx = min(start_idx + args.max_frames, total_available)
    else:
        end_idx = total_available
    selected_files = image_files[start_idx:end_idx]
    print(f"[*] Processing frames {start_idx} to {end_idx - 1} (Total: {len(selected_files)} frames)")

    # Load YOLOv8-Seg model
    print(f"[*] Loading model: {args.model} ...")
    model = YOLO(args.model)

    # Resolve target class IDs from model.names
    requested_classes = [c.strip().lower() for c in args.classes.split(",") if c.strip()]
    model_names_lower = {k: v.lower() for k, v in model.names.items()}
    
    target_class_ids = []
    matched_class_names = {}
    for cls_id, name in model_names_lower.items():
        if name in requested_classes:
            target_class_ids.append(cls_id)
            matched_class_names[cls_id] = model.names[cls_id]

    if not target_class_ids:
        print(f"[!] Error: None of requested classes {requested_classes} found in model classes:")
        print(f"    Available: {list(model.names.values())[:10]}...")
        sys.exit(1)

    print(f"[+] Active filter classes ({len(target_class_ids)}): {list(matched_class_names.values())}")
    print(f"    Class IDs in model: {target_class_ids}")
    print(f"[*] Confidence threshold: {args.conf} | IoU: {args.iou}")
    print("=" * 70)

    # Initialize video writer if requested
    video_writer = None
    if args.save_video and len(selected_files) > 0:
        first_img = cv2.imread(str(selected_files[0]))
        h, w = first_img.shape[:2]
        video_path = str(out_path / "kitti_01_yolov8seg_demo.mp4")
        # Dashboard is 2x height
        video_writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (w, h * 2),
        )
        print(f"[*] Video output will be saved to: {video_path}")

    # Tracking metrics
    class_detection_counts = {name: 0 for name in matched_class_names.values()}
    latencies = []
    dynamic_pixel_ratios = []

    paused = False

    print("\n--- Starting Inference Loop ---")
    for frame_idx, img_file in enumerate(selected_files):
        current_frame_id = start_idx + frame_idx
        img_bgr = cv2.imread(str(img_file))
        if img_bgr is None:
            print(f"[!] Warning: Failed to read {img_file}, skipping.")
            continue

        h, w = img_bgr.shape[:2]

        t0 = time.perf_counter()
        # Predict with Ultralytics YOLOv8-Seg filtered to target classes
        results = model.predict(
            source=img_bgr,
            classes=target_class_ids,
            conf=args.conf,
            iou=args.iou,
            device=device,
            verbose=False,
        )
        t_infer_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(t_infer_ms)

        res = results[0]
        # Native plot with boxes, masks, confidences
        annotated_bgr = res.plot(labels=True, boxes=True, masks=True)

        # Extract binary dynamic mask M(x, y)
        binary_mask = create_dynamic_mask(res, h, w)
        dynamic_px = np.count_nonzero(binary_mask)
        dynamic_ratio = (dynamic_px / (h * w)) * 100.0
        dynamic_pixel_ratios.append(dynamic_ratio)

        # Count detected instances per class
        frame_detections = {}
        if res.boxes is not None and len(res.boxes) > 0:
            for cls_tensor in res.boxes.cls:
                cid = int(cls_tensor.item())
                cname = matched_class_names.get(cid, str(cid))
                class_detection_counts[cname] = class_detection_counts.get(cname, 0) + 1
                frame_detections[cname] = frame_detections.get(cname, 0) + 1

        # Format info overlay
        det_summary = ", ".join([f"{k}: {v}" for k, v in frame_detections.items()]) if frame_detections else "None"
        info_lines = [
            f"KITTI Seq 01 | Frame: {current_frame_id:06d} ({frame_idx + 1}/{len(selected_files)}) | Device: {device}",
            f"Inference Latency: {t_infer_ms:.1f} ms ({1000.0 / max(1e-3, t_infer_ms):.1f} FPS) | Conf: {args.conf}",
            f"Detections: {det_summary} | Dynamic Area: {dynamic_ratio:.2f}% ({dynamic_px:,} px)",
        ]

        # Compose dashboard (Annotated image + Dynamic Mask view)
        dashboard = create_dashboard_frame(img_bgr, annotated_bgr, binary_mask, info_lines)

        # Save files
        stem = f"{current_frame_id:06d}"
        if args.save_masks:
            cv2.imwrite(str(mask_out_path / f"{stem}_mask.png"), binary_mask)
        if args.save_images:
            cv2.imwrite(str(vis_out_path / f"{stem}_dashboard.jpg"), dashboard)
        if video_writer is not None:
            video_writer.write(dashboard)

        # Console log
        if (frame_idx + 1) % 10 == 0 or frame_idx == 0 or frame_idx == len(selected_files) - 1:
            print(
                f"[Frame {current_frame_id:06d}] Latency: {t_infer_ms:5.1f} ms | "
                f"Objects: {sum(frame_detections.values()):2d} ({det_summary}) | "
                f"Dynamic Area: {dynamic_ratio:5.2f}%"
            )

        # Interactive display window
        if args.show:
            cv2.imshow("YOLOv8-Seg KITTI 01 Dynamic Test", dashboard)
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            if key == ord("q"):
                print("[*] Quit requested by user.")
                break
            elif key == ord(" "):
                paused = not paused
                print(f"[*] {'Paused' if paused else 'Resumed'}")

    if video_writer is not None:
        video_writer.release()
        print(f"[+] Video saved: {out_path / 'kitti_01_yolov8seg_demo.mp4'}")

    if args.show:
        cv2.destroyAllWindows()

    # Final summary statistics
    avg_latency = np.mean(latencies) if latencies else 0.0
    avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    avg_dynamic_area = np.mean(dynamic_pixel_ratios) if dynamic_pixel_ratios else 0.0

    print("\n" + "=" * 70)
    print(" SUMMARY REPORT: KITTI 01 DYNAMIC SEGMENTATION TEST")
    print("=" * 70)
    print(f"[*] Total frames processed  : {len(latencies)}")
    print(f"[*] Average latency / frame : {avg_latency:.2f} ms (~{avg_fps:.1f} FPS)")
    print(f"[*] Average dynamic area    : {avg_dynamic_area:.2f}% of pixels")
    print("[*] Detected instances breakdown:")
    for cname, count in class_detection_counts.items():
        print(f"    - {cname:<12}: {count:4d} instances detected")
    print(f"[+] Annotated visual results: {vis_out_path}")
    print(f"[+] Binary dynamic masks    : {mask_out_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
