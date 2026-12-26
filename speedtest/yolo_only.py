#!/usr/bin/env python3
"""Benchmark per-frame YOLO fan detection without optical flow or video writing.

Run both speed tests on the same video segment for a useful comparison:
  .\\Scripts\\python.exe speedtest\\yolo_only.py --video "D:\\dataSet\\clip.mp4" --start 250 --max-frames 500 --device 0
"""
import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--model", default="models/YOLO_trained_700.pt",
                        help="Trained YOLO weights with a fan class")
    parser.add_argument("--fan-class", default="fan")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="YOLO device, e.g. 0 or cpu")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes to end")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Frames used to warm up the model, excluded from timing")
    parser.add_argument("--out", default="speedtest/results/yolo_only.csv")
    args = parser.parse_args()
    if args.start < 0 or args.max_frames < 0 or args.warmup < 0:
        parser.error("--start, --max-frames and --warmup must be non-negative")

    video = Path(args.video)
    model_path = Path(args.model)
    if not video.is_file():
        raise SystemExit(f"Video not found: {video}")
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    fan_ids = [class_id for class_id, name in model.names.items()
               if name.casefold() == args.fan_class.casefold()]
    if not fan_ids:
        raise SystemExit(f"Class '{args.fan_class}' not found in model classes {model.names}")
    fan_id = fan_ids[0]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise SystemExit("Video has invalid FPS.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(args.start * fps)))

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    elapsed_inference = 0.0
    loop_start = time.perf_counter()
    frame_index = 0
    try:
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["frame", "time_s", "inference_ms", "fan_detections"],
            )
            writer.writeheader()
            while args.max_frames == 0 or frame_index < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                started = time.perf_counter()
                result = model.predict(
                    frame, conf=args.conf, imgsz=args.imgsz,
                    device=args.device, verbose=False,
                )[0]
                if args.device != "cpu" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - started) * 1000
                fan_count = sum(int(box.cls[0]) == fan_id for box in result.boxes)

                if frame_index >= args.warmup:
                    row = {
                        "frame": frame_index,
                        "time_s": round(args.start + frame_index / fps, 3),
                        "inference_ms": round(inference_ms, 3),
                        "fan_detections": fan_count,
                    }
                    writer.writerow(row)
                    rows.append(row)
                    elapsed_inference += inference_ms / 1000
                frame_index += 1
                if frame_index % 100 == 0:
                    print(f"[INFO] processed {frame_index} frames")
    finally:
        cap.release()

    total_s = time.perf_counter() - loop_start
    timed_frames = len(rows)
    print(f"[OK] Frames read: {frame_index}; timed after warm-up: {timed_frames}")
    if timed_frames:
        print(f"[RESULT] YOLO inference total: {elapsed_inference:.2f} s")
        print(f"[RESULT] Average inference: {elapsed_inference * 1000 / timed_frames:.2f} ms/frame")
        print(f"[RESULT] Inference throughput: {timed_frames / elapsed_inference:.2f} frames/s")
        print(f"[RESULT] Total loop wall time: {total_s:.2f} s "
              f"({timed_frames / total_s:.2f} timed frames/s)")
    print(f"[OK] Per-frame timings: {os.path.abspath(output)}")


if __name__ == "__main__":
    main()
