#!/usr/bin/env python3
"""Experiment with fan motion measured by sparse optical flow.

The fan detector finds a bounding box in each frame; no saved fan ROI is used.
Shi-Tomasi points are tracked with Lucas-Kanade optical flow. Motion measured
inside each fan box is compared with a robust camera-motion estimate from
background points outside all detected fan boxes.

Example:
  .\\Scripts\\python.exe opticalflowTest.py --video "path\\to\\video.avi"
  .\\Scripts\\python.exe opticalflowTest.py --video "path\\to\\video.avi" --gt gt.json

Outputs:
  fan_out\\opticalflow_test\\flow_scores.csv
  fan_out\\opticalflow_test\\opticalflow_result.mp4
  fan_out\\opticalflow_test\\summary.json
"""
import argparse
import csv
import json
import math
import os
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


def detect_fans(model, frame, fan_class_id, confidence, imgsz, device):
    result = model.predict(frame, conf=confidence, imgsz=imgsz,
                           device=device, verbose=False)[0]
    height, width = frame.shape[:2]
    boxes = []
    for detection in result.boxes:
        if int(detection.cls[0]) != fan_class_id:
            continue
        box = detection.xyxy[0].detach().cpu().numpy()
        boxes.append((clamp_box(box, width, height), float(detection.conf[0])))
    boxes.sort(key=lambda item: (item[0][0] + item[0][2]) / 2)
    return boxes


def points_in_box(points, box):
    x1, y1, x2, y2 = box
    return ((points[:, 0] >= x1) & (points[:, 0] < x2)
            & (points[:, 1] >= y1) & (points[:, 1] < y2))


def make_feature_mask(shape, boxes):
    mask = np.full(shape, 255, dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = 0
    return mask


def find_points(gray, box=None, exclude_boxes=None, max_corners=250):
    if box is None:
        mask = make_feature_mask(gray.shape, exclude_boxes or [])
    else:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = 255
    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=4,
        blockSize=7,
        mask=mask,
    )
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2).astype(np.float32)


def track_points(previous_gray, current_gray, points):
    if len(points) == 0:
        return points, points, np.zeros(0, dtype=bool)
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
        return points[:0], points[:0], np.zeros(0, dtype=bool)
    old = points
    new = tracked.reshape(-1, 2)
    good = status.reshape(-1).astype(bool)
    finite = np.isfinite(new).all(axis=1)
    good &= finite
    height, width = current_gray.shape
    good &= ((new[:, 0] >= 0) & (new[:, 0] < width)
             & (new[:, 1] >= 0) & (new[:, 1] < height))
    return old[good], new[good], good


def estimate_camera_motion(previous_gray, current_gray, previous_boxes, current_boxes,
                           max_points):
    points = find_points(previous_gray, exclude_boxes=previous_boxes,
                         max_corners=max_points)
    old, new, _ = track_points(previous_gray, current_gray, points)
    if len(old):
        outside_current_fans = np.ones(len(new), dtype=bool)
        for box in current_boxes:
            outside_current_fans &= ~points_in_box(new, box)
        old, new = old[outside_current_fans], new[outside_current_fans]
    if len(old) < 8:
        return None, len(old), 0

    transform, inliers = cv2.estimateAffinePartial2D(
        old,
        new,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    inlier_count = int(inliers.sum()) if inliers is not None else 0
    if transform is None or inlier_count < 6 or not np.isfinite(transform).all():
        return None, len(old), inlier_count
    return transform.astype(np.float32), len(old), inlier_count


def match_boxes(previous_boxes, current_boxes):
    """Greedily pair detections by normalized center distance."""
    candidates = []
    for previous_index, previous_box in enumerate(previous_boxes):
        px = (previous_box[0] + previous_box[2]) / 2
        py = (previous_box[1] + previous_box[3]) / 2
        previous_diag = math.hypot(previous_box[2] - previous_box[0],
                                   previous_box[3] - previous_box[1])
        for current_index, current_box in enumerate(current_boxes):
            cx = (current_box[0] + current_box[2]) / 2
            cy = (current_box[1] + current_box[3]) / 2
            current_diag = math.hypot(current_box[2] - current_box[0],
                                      current_box[3] - current_box[1])
            scale = max(previous_diag, current_diag, 1.0)
            normalized_distance = math.hypot(px - cx, py - cy) / scale
            if normalized_distance <= 1.0:
                candidates.append((normalized_distance, previous_index, current_index))
    candidates.sort()
    used_previous, used_current, pairs = set(), set(), []
    for _, previous_index, current_index in candidates:
        if previous_index not in used_previous and current_index not in used_current:
            used_previous.add(previous_index)
            used_current.add(current_index)
            pairs.append((previous_index, current_index))
    return pairs


def camera_prediction(points, transform):
    return points @ transform[:, :2].T + transform[:, 2]


def score_fan(previous_gray, current_gray, previous_box, current_box,
              camera_transform, flow_threshold, min_tracks, max_points):
    points = find_points(previous_gray, box=previous_box, max_corners=max_points)
    old, new, _ = track_points(previous_gray, current_gray, points)
    if len(old):
        old, new = old[points_in_box(new, current_box)], new[points_in_box(new, current_box)]
    if len(old) < min_tracks:
        return {
            "tracked_points": len(old),
            "flow_p90_px": "",
            "moving_fraction": "",
            "mean_residual_flow_px": "",
            "score": "",
            "residuals": np.empty((0, 2), dtype=np.float32),
            "old_points": old,
        }

    if camera_transform is None:
        residuals = new - old
    else:
        residuals = new - camera_prediction(old, camera_transform)
    magnitudes = np.linalg.norm(residuals, axis=1)
    moving_fraction = float(np.mean(magnitudes >= flow_threshold))
    return {
        "tracked_points": len(old),
        "flow_p90_px": float(np.percentile(magnitudes, 90)),
        "moving_fraction": moving_fraction,
        "mean_residual_flow_px": float(np.mean(magnitudes)),
        "score": moving_fraction,
        "residuals": residuals,
        "old_points": old,
    }


def ground_truth_label(time_s, segments):
    for _, start_s, end_s, label in segments:
        if float(start_s) <= time_s < float(end_s):
            label = int(label)
            return None if label < 0 else label
    return None


def calculate_auc(scores, labels):
    positive = np.asarray([s for s, y in zip(scores, labels) if y == 1], dtype=float)
    negative = np.asarray([s for s, y in zip(scores, labels) if y == 0], dtype=float)
    if not len(positive) or not len(negative):
        return None
    comparisons = positive[:, None] - negative[None, :]
    return float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0))
                 / comparisons.size)


def draw_result(frame, detections, results, camera_ok, camera_inliers, flow_threshold):
    for fan_index, (box, confidence) in enumerate(detections):
        x1, y1, x2, y2 = box
        result = results.get(fan_index)
        color = (0, 200, 0) if result and result["score"] != "" else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if result is None or result["score"] == "":
            text = f"fan {fan_index} conf={confidence:.2f} flow=insufficient points"
        else:
            text = (f"fan {fan_index} conf={confidence:.2f} "
                    f"moving={result['score']:.2f} p90={result['flow_p90_px']:.1f}px")
            for point, vector in zip(result["old_points"], result["residuals"]):
                if float(np.linalg.norm(vector)) < flow_threshold:
                    continue
                start = tuple(np.round(point).astype(int))
                end = tuple(np.round(point + vector).astype(int))
                cv2.arrowedLine(frame, start, end, (0, 0, 255), 1, tipLength=0.3)
        cv2.putText(frame, text, (x1, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    camera_text = (f"background motion compensated (inliers={camera_inliers})"
                   if camera_ok else "background motion unavailable; raw flow shown")
    cv2.putText(frame, camera_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 0), 2, cv2.LINE_AA)


def run(args):
    from ultralytics import YOLO

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Model file not found: {model_path}")
    video_path = Path(args.video)
    if not video_path.is_file():
        raise SystemExit(f"Video file not found: {video_path}")

    model = YOLO(str(model_path))
    fan_ids = [class_id for class_id, name in model.names.items()
               if name.casefold() == args.fan_class.casefold()]
    if not fan_ids:
        raise SystemExit(
            f"Class '{args.fan_class}' was not found in model classes: {model.names}"
        )
    fan_class_id = fan_ids[0]

    segments = None
    if args.gt:
        with open(args.gt, "r", encoding="utf-8") as handle:
            segments = json.load(handle)
        if not isinstance(segments, list):
            raise SystemExit("Ground truth must be a JSON list of [name, start, end, label].")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise SystemExit("Video has invalid FPS.")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = max(0, int(round(args.start * fps)))
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "flow_scores.csv")
    video_out_path = os.path.join(args.out, "opticalflow_result.mp4")
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            video_out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Could not create output video: {video_out_path}")

    columns = [
        "time_s", "fan_index", "detection_confidence", "tracked_points",
        "background_tracks", "background_inliers", "camera_compensated",
        "flow_p90_px", "mean_residual_flow_px", "moving_fraction", "score", "gt_on",
    ]
    rows = []
    previous_gray = None
    previous_detections = []
    frame_index = 0
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=columns)
            csv_writer.writeheader()
            while args.max_frames <= 0 or frame_index < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detections = detect_fans(
                    model, frame, fan_class_id, args.conf, args.imgsz, args.device
                )
                current_boxes = [box for box, _ in detections]
                results = {}
                camera_transform = None
                background_tracks = 0
                background_inliers = 0

                if previous_gray is not None:
                    camera_transform, background_tracks, background_inliers = (
                        estimate_camera_motion(
                            previous_gray, current_gray,
                            [box for box, _ in previous_detections],
                            current_boxes,
                            args.max_background_points,
                        )
                    )
                    for previous_index, current_index in match_boxes(
                            [box for box, _ in previous_detections], current_boxes):
                        result = score_fan(
                            previous_gray,
                            current_gray,
                            previous_detections[previous_index][0],
                            current_boxes[current_index],
                            camera_transform,
                            args.flow_threshold,
                            args.min_tracks,
                            args.max_fan_points,
                        )
                        results[current_index] = result

                time_s = args.start + frame_index / fps
                label = ground_truth_label(time_s, segments) if segments is not None else None
                for fan_index, (box, confidence) in enumerate(detections):
                    result = results.get(fan_index, {})
                    row = {
                        "time_s": round(time_s, 3),
                        "fan_index": fan_index,
                        "detection_confidence": round(confidence, 4),
                        "tracked_points": result.get("tracked_points", 0),
                        "background_tracks": background_tracks,
                        "background_inliers": background_inliers,
                        "camera_compensated": int(camera_transform is not None),
                        "flow_p90_px": result.get("flow_p90_px", ""),
                        "mean_residual_flow_px": result.get("mean_residual_flow_px", ""),
                        "moving_fraction": result.get("moving_fraction", ""),
                        "score": result.get("score", ""),
                        "gt_on": "" if label is None else label,
                    }
                    csv_writer.writerow(row)
                    rows.append(row)

                if writer is not None:
                    draw_result(
                        frame, detections, results, camera_transform is not None,
                        background_inliers, args.flow_threshold,
                    )
                    writer.write(frame)

                previous_gray = current_gray
                previous_detections = detections
                frame_index += 1
                if frame_index % 100 == 0:
                    print(f"[INFO] processed {frame_index} frames")
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_index == 0:
        raise SystemExit("No frames were read from the selected video/time range.")
    if not rows:
        raise SystemExit(
            "The detector found no fan boxes. Try the other model with --model, "
            "or lower --conf after checking the detections."
        )

    metrics = {}
    if segments is not None:
        for fan_index in sorted({int(row["fan_index"]) for row in rows}):
            selected = [
                row for row in rows
                if int(row["fan_index"]) == fan_index
                and row["score"] != ""
                and row["gt_on"] in (0, 1)
            ]
            auc = calculate_auc(
                [float(row["score"]) for row in selected],
                [int(row["gt_on"]) for row in selected],
            )
            metrics[str(fan_index)] = {
                "labeled_scores": len(selected),
                "auc": auc,
                "note": None if auc is not None
                else "AUC needs valid optical-flow scores in both ON and OFF segments.",
            }

    summary = {
        "video": str(video_path),
        "model": str(model_path),
        "frames_processed": frame_index,
        "fps": fps,
        "flow_threshold_px_per_frame": args.flow_threshold,
        "max_background_points": args.max_background_points,
        "max_fan_points": args.max_fan_points,
        "imgsz": args.imgsz,
        "camera_compensation": "background sparse-flow affine transform; raw flow if unavailable",
        "metrics_by_fan": metrics,
        "csv": csv_path,
        "annotated_video": None if args.no_video else video_out_path,
    }
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"[OK] Processed {frame_index} frames.")
    print(f"[OK] Scores: {csv_path}")
    if not args.no_video:
        print(f"[OK] Annotated video: {video_out_path}")
    if metrics:
        for fan_index, result in metrics.items():
            auc_text = "not available" if result["auc"] is None else f"{result['auc']:.3f}"
            print(f"[INFO] fan {fan_index}: AUC={auc_text}, "
                  f"labeled scores={result['labeled_scores']}")
    print(f"[OK] Summary: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--model", default="models/YOLO_trained_700.pt", help="YOLO model path")
    parser.add_argument("--fan-class", default="fan", help="Fan class name in the model")
    parser.add_argument("--conf", type=float, default=0.25, help="Fan detection confidence")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument("--device", default=None, help="YOLO device, e.g. cpu or 0")
    parser.add_argument("--start", type=float, default=0.0, help="Video start time in seconds")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames; 0 means all")
    parser.add_argument("--flow-threshold", type=float, default=1.0,
                        help="Residual flow magnitude (pixels/frame) counted as moving")
    parser.add_argument("--min-tracks", type=int, default=5,
                        help="Minimum fan feature tracks needed for a score")
    parser.add_argument("--max-background-points", type=int, default=100,
                        help="Maximum sparse-flow points used to estimate camera motion")
    parser.add_argument("--max-fan-points", type=int, default=60,
                        help="Maximum sparse-flow points tracked inside each fan box")
    parser.add_argument("--gt", default=None,
                        help="Optional JSON timeline for AUC; rows: [name,start,end,fan_on]")
    parser.add_argument("--out", default="fan_out/opticalflow_test", help="Output directory")
    parser.add_argument("--no-video", action="store_true", help="Do not write annotated video")
    args = parser.parse_args()
    if args.start < 0:
        parser.error("--start must be non-negative")
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    if args.flow_threshold <= 0:
        parser.error("--flow-threshold must be positive")
    if args.min_tracks < 1:
        parser.error("--min-tracks must be at least 1")
    if args.max_background_points < 8:
        parser.error("--max-background-points must be at least 8")
    if args.max_fan_points < args.min_tracks:
        parser.error("--max-fan-points must be at least --min-tracks")
    run(args)


if __name__ == "__main__":
    main()
