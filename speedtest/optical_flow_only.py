#!/usr/bin/env python3
"""Benchmark sparse optical flow without YOLO.

Fan boxes are read from an ROI JSON file and treated as fixed inputs. This
times feature detection/tracking and background camera-motion compensation,
not fan detection.

Run both speed tests on the same video segment:
  .\\Scripts\\python.exe speedtest\\optical_flow_only.py --video "D:\\dataSet\\clip.mp4" --start 250 --max-frames 500
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


def clamp_box(box, width, height):
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def points_in_box(points, box):
    x1, y1, x2, y2 = box
    return ((points[:, 0] >= x1) & (points[:, 0] < x2)
            & (points[:, 1] >= y1) & (points[:, 1] < y2))


def find_points(gray, box=None, exclude_boxes=None, max_points=60):
    if box is None:
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x1, y1, x2, y2 in exclude_boxes or []:
            mask[y1:y2, x1:x2] = 0
    else:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = 255
    found = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_points,
        qualityLevel=0.01,
        minDistance=4,
        blockSize=7,
        mask=mask,
    )
    if found is None:
        return np.empty((0, 2), dtype=np.float32)
    return found.reshape(-1, 2).astype(np.float32)


def track_points(previous_gray, current_gray, points):
    if len(points) == 0:
        return points, points
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points.reshape(-1, 1, 2),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if tracked is None or status is None:
        return points[:0], points[:0]
    old = points
    new = tracked.reshape(-1, 2)
    good = status.reshape(-1).astype(bool) & np.isfinite(new).all(axis=1)
    height, width = current_gray.shape
    good &= ((new[:, 0] >= 0) & (new[:, 0] < width)
             & (new[:, 1] >= 0) & (new[:, 1] < height))
    return old[good], new[good]


def estimate_camera_motion(previous_gray, current_gray, boxes, max_points):
    points = find_points(previous_gray, exclude_boxes=boxes, max_points=max_points)
    old, new = track_points(previous_gray, current_gray, points)
    if len(new):
        outside_boxes = np.ones(len(new), dtype=bool)
        for box in boxes:
            outside_boxes &= ~points_in_box(new, box)
        old, new = old[outside_boxes], new[outside_boxes]
    if len(old) < 8:
        return None, len(old)
    transform, inliers = cv2.estimateAffinePartial2D(
        old,
        new,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    if transform is None or inliers is None or int(inliers.sum()) < 6:
        return None, len(old)
    return transform.astype(np.float32), len(old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--rois", default="motion/data/rois.json",
                        help="JSON with fan boxes; used instead of YOLO")
    parser.add_argument("--roi-mode", choices=["box", "strip"], default="box")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes to end")
    parser.add_argument("--max-background-points", type=int, default=100)
    parser.add_argument("--max-fan-points", type=int, default=60)
    parser.add_argument("--no-camera-compensation", action="store_true",
                        help="Skip background feature tracking and affine estimation")
    parser.add_argument("--out", default="speedtest/results/optical_flow_only.csv")
    args = parser.parse_args()
    if args.start < 0 or args.max_frames < 0:
        parser.error("--start and --max-frames must be non-negative")
    if args.max_background_points < 8 or args.max_fan_points < 1:
        parser.error("Point limits must be positive; background needs at least 8")

    video = Path(args.video)
    roi_path = Path(args.rois)
    if not video.is_file():
        raise SystemExit(f"Video not found: {video}")
    if not roi_path.is_file():
        raise SystemExit(f"ROI JSON not found: {roi_path}")
    with roi_path.open("r", encoding="utf-8") as handle:
        roi_data = json.load(handle)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise SystemExit("Video has invalid FPS.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi_size = roi_data.get("frame_size")
    if roi_size and list(roi_size) != [width, height]:
        cap.release()
        raise SystemExit(
            f"ROI frame size {roi_size} does not match video size {[width, height]}"
        )
    roi_key = "box" if args.roi_mode == "box" else "strip"
    boxes = []
    for fan in roi_data.get("fans", []):
        roi = fan.get(roi_key)
        if roi is None:
            cap.release()
            raise SystemExit(f"Fan {fan.get('id')} has no '{roi_key}' ROI.")
        boxes.append(clamp_box(roi, width, height))
    if not boxes:
        cap.release()
        raise SystemExit("No fan boxes found in ROI JSON.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(args.start * fps)))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous_gray = None
    frame_index = 0
    rows = []
    loop_start = time.perf_counter()
    try:
        with output.open("w", newline="", encoding="utf-8") as handle:
            fields = [
                "frame", "time_s", "background_ms", "fan_flow_ms",
                "flow_total_ms", "background_tracks", "fan_tracks",
                "mean_fan_motion_px",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            while args.max_frames == 0 or frame_index < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                background_ms = 0.0
                fan_flow_ms = 0.0
                background_tracks = 0
                fan_track_counts = []
                fan_motion_values = []

                if previous_gray is not None:
                    if args.no_camera_compensation:
                        camera_transform = None
                    else:
                        started = time.perf_counter()
                        camera_transform, background_tracks = estimate_camera_motion(
                            previous_gray, current_gray, boxes,
                            args.max_background_points,
                        )
                        background_ms = (time.perf_counter() - started) * 1000

                    started = time.perf_counter()
                    for box in boxes:
                        points = find_points(
                            previous_gray, box=box, max_points=args.max_fan_points
                        )
                        old, new = track_points(previous_gray, current_gray, points)
                        if len(new):
                            old, new = old[points_in_box(new, box)], new[points_in_box(new, box)]
                        fan_track_counts.append(len(old))
                        if len(old):
                            if camera_transform is None:
                                residuals = new - old
                            else:
                                predicted = old @ camera_transform[:, :2].T + camera_transform[:, 2]
                                residuals = new - predicted
                            fan_motion_values.extend(
                                np.linalg.norm(residuals, axis=1).tolist()
                            )
                    fan_flow_ms = (time.perf_counter() - started) * 1000

                    row = {
                        "frame": frame_index,
                        "time_s": round(args.start + frame_index / fps, 3),
                        "background_ms": round(background_ms, 3),
                        "fan_flow_ms": round(fan_flow_ms, 3),
                        "flow_total_ms": round(background_ms + fan_flow_ms, 3),
                        "background_tracks": background_tracks,
                        "fan_tracks": sum(fan_track_counts),
                        "mean_fan_motion_px": (
                            round(float(np.mean(fan_motion_values)), 4)
                            if fan_motion_values else ""
                        ),
                    }
                    writer.writerow(row)
                    rows.append(row)

                previous_gray = current_gray
                frame_index += 1
                if frame_index % 100 == 0:
                    print(f"[INFO] processed {frame_index} frames")
    finally:
        cap.release()

    total_s = time.perf_counter() - loop_start
    timed_frames = len(rows)
    flow_s = sum(float(row["flow_total_ms"]) for row in rows) / 1000
    print(f"[OK] Frames read: {frame_index}; flow measurements: {timed_frames}")
    print(f"[INFO] Fixed ROI boxes: {len(boxes)} from {roi_path} ({args.roi_mode} mode)")
    print(f"[RESULT] Optical-flow compute total: {flow_s:.2f} s")
    if timed_frames:
        print(f"[RESULT] Average flow compute: {flow_s * 1000 / timed_frames:.2f} ms/frame")
        print(f"[RESULT] Flow-only throughput: {timed_frames / flow_s:.2f} frames/s"
              if flow_s > 0 else "[RESULT] Flow-only throughput: n/a")
    print(f"[RESULT] Total loop wall time, including decode: {total_s:.2f} s "
          f"({timed_frames / total_s:.2f} measurements/s)" if total_s > 0 else "")
    print(f"[OK] Per-frame timings: {os.path.abspath(output)}")


if __name__ == "__main__":
    main()
