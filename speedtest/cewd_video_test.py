import argparse, csv, json, math, time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def clamp_box(box, w, h):
    x1, y1, x2, y2 = map(lambda x: int(round(float(x))), box)
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def inside(points, box):
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    x1, y1, x2, y2 = box
    return ((points[:, 0] >= x1) & (points[:, 0] < x2) &
            (points[:, 1] >= y1) & (points[:, 1] < y2))


def detect_points(gray, box=None, exclude=(), limit=150):
    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8) if box is not None else np.full((h, w), 255, np.uint8)
    if box is not None:
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = 255
    else:
        for x1, y1, x2, y2 in exclude:
            mask[y1:y2, x1:x2] = 0
    p = cv2.goodFeaturesToTrack(gray, maxCorners=limit, qualityLevel=.01,
                                minDistance=5, blockSize=7, mask=mask)
    return np.empty((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)


def track_all(prev_gray, gray, groups):
    """One LK call for background points and all fan point groups."""
    sizes = [len(g) for g in groups]
    nonempty = [g for g in groups if len(g)]
    if not nonempty:
        return [(np.empty((0, 2), np.float32),) * 2 for _ in groups]
    all_old = np.concatenate(nonempty).astype(np.float32)
    new, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, all_old.reshape(-1, 1, 2), None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
    if new is None or status is None:
        return [(np.empty((0, 2), np.float32),) * 2 for _ in groups]
    new = new.reshape(-1, 2)
    good = status.reshape(-1).astype(bool) & np.isfinite(new).all(axis=1)
    h, w = gray.shape
    good &= (new[:, 0] >= 0) & (new[:, 0] < w) & (new[:, 1] >= 0) & (new[:, 1] < h)
    result, offset = [], 0
    for old_group, n in zip(groups, sizes):
        if n:
            mask = good[offset:offset+n]
            result.append((old_group[mask], new[offset:offset+n][mask]))
        else:
            result.append((np.empty((0, 2), np.float32),) * 2)
        offset += n
    return result


def match_boxes(old_boxes, new_boxes):
    candidates = []
    for i, a in enumerate(old_boxes):
        ax, ay = (a[0]+a[2])/2, (a[1]+a[3])/2
        ad = max(1, math.hypot(a[2]-a[0], a[3]-a[1]))
        for j, b in enumerate(new_boxes):
            bx, by = (b[0]+b[2])/2, (b[1]+b[3])/2
            bd = max(1, math.hypot(b[2]-b[0], b[3]-b[1]))
            d = math.hypot(ax-bx, ay-by) / max(ad, bd)
            if d < 1.0:
                candidates.append((d, i, j))
    used_i, used_j, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); pairs.append((i, j))
    return pairs


def add_new_points(gray, tracked, box=None, exclude=(), limit=80, min_distance=5):
    if len(tracked) >= limit:
        return tracked[:limit]
    fresh = detect_points(gray, box, exclude, limit)
    if len(tracked) and len(fresh):
        keep = [p for p in fresh if np.min(np.linalg.norm(tracked-p, axis=1)) > min_distance]
        fresh = np.asarray(keep, np.float32) if keep else np.empty((0, 2), np.float32)
    merged = np.concatenate([tracked, fresh]) if len(fresh) else tracked
    return merged[:limit]


def class_id(names, aliases):
    aliases = {x.casefold() for x in aliases}
    for i, name in names.items():
        if str(name).casefold() in aliases:
            return int(i)
    return None


def main():
    ap = argparse.ArgumentParser(description="CEWD optimized recorded-video test")
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="models/YOLO_trained_700.pt")
    ap.add_argument("--out", default="speedtest/results/cewd_video_test")
    ap.add_argument("--device", default="0", help="0 for NVIDIA GPU; cpu for CPU")
    ap.add_argument("--half", action="store_true", help="FP16 inference (GPU)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=.25)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--flow-threshold", type=float, default=1.0,
                    help="Residual movement threshold in pixels/source-frame")
    ap.add_argument("--min-fan-points", type=int, default=5)
    ap.add_argument("--fan-features", type=int, default=80)
    ap.add_argument("--background-features", type=int, default=180)
    ap.add_argument("--replenish-every", type=int, default=10)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    video, weights = Path(a.video), Path(a.model)
    if not video.is_file(): raise SystemExit(f"Video not found: {video}")
    if not weights.is_file(): raise SystemExit(f"Model not found: {weights}")
    if a.replenish_every < 1: raise SystemExit("--replenish-every must be >= 1")

    cuda = torch.cuda.is_available() and a.device != "cpu"
    device = a.device if cuda else "cpu"
    half = bool(a.half and cuda)
    if cuda:
        print("[GPU]", torch.cuda.get_device_name(0), "| FP16:", half)
    else:
        print("[INFO] Running on CPU")

    model = YOLO(str(weights))
    names = model.names
    fan_id = class_id(names, ["fan"])
    person_id = class_id(names, ["person", "people"])
    light_id = class_id(names, ["light_on", "light", "light-on"])
    if fan_id is None:
        raise SystemExit(f"No fan class found. Model classes: {names}")
    print("[INFO] Model classes:", names)
    print(f"[INFO] IDs: fan={fan_id}, person={person_id}, light={light_id}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0: raise SystemExit("Invalid video FPS")
    start_frame = max(0, int(round(a.start * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    csv_path = out/"cewd_frame_metrics.csv"
    video_path = out/"cewd_annotated.mp4"
    summary_path = out/"cewd_summary.json"
    writer = None
    if not a.no_video:
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened(): raise SystemExit(f"Cannot create {video_path}")

    prev_gray = None
    prev_fans = []  # [{"box": xyxy, "points": Nx2}]
    bg_points = np.empty((0, 2), np.float32)
    yolo_ms_list, flow_ms_list, total_ms_list = [], [], []
    frame_no, started = 0, time.perf_counter()
    columns = ["frame", "time_s", "yolo_ms", "flow_ms", "total_ms", "processing_fps",
               "fan_index", "fan_conf", "fan_points", "moving_fraction", "flow_p90_px",
               "background_tracks", "background_inliers", "camera_compensated",
               "person_count", "light_count"]

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            cw = csv.DictWriter(f, fieldnames=columns); cw.writeheader()
            while a.max_frames <= 0 or frame_no < a.max_frames:
                ok, frame = cap.read()
                if not ok: break
                t_frame = time.perf_counter()
                absolute_frame = start_frame + frame_no
                time_s = absolute_frame / fps
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # One YOLO inference per source frame, returning all classes.
                if cuda: torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=device,
                                     half=half, verbose=False)[0]
                if cuda: torch.cuda.synchronize()
                yolo_ms = (time.perf_counter()-t0)*1000

                detections, fan_dets = [], []
                person_count = light_count = 0
                for b in pred.boxes:
                    cid = int(b.cls[0].item())
                    conf = float(b.conf[0].item())
                    box = clamp_box(b.xyxy[0].detach().cpu().numpy(), w, h)
                    detections.append((cid, conf, box))
                    if person_id is not None and cid == person_id: person_count += 1
                    if light_id is not None and cid == light_id: light_count += 1
                    if cid == fan_id: fan_dets.append((box, conf))
                fan_dets.sort(key=lambda x: (x[0][0]+x[0][2])/2)
                current_boxes = [x[0] for x in fan_dets]

                t_flow = time.perf_counter()
                fan_results, next_fans = {}, []
                camera = None
                bg_count = bg_inliers = 0
                current_points = {}

                if prev_gray is not None:
                    groups = [bg_points] + [s["points"] for s in prev_fans]
                    tracked = track_all(prev_gray, gray, groups)
                    old_bg, new_bg = tracked[0]
                    # Exclude current fan boxes from background camera-motion estimation.
                    keep = np.ones(len(new_bg), dtype=bool)
                    for box in current_boxes: keep &= ~inside(new_bg, box)
                    old_bg, new_bg = old_bg[keep], new_bg[keep]
                    bg_count = len(old_bg)
                    if bg_count >= 8:
                        M, inliers = cv2.estimateAffinePartial2D(
                            old_bg, new_bg, method=cv2.RANSAC,
                            ransacReprojThreshold=3, maxIters=1500,
                            confidence=.99, refineIters=5)
                        bg_inliers = int(inliers.sum()) if inliers is not None else 0
                        if M is not None and bg_inliers >= 6 and np.isfinite(M).all():
                            camera = M.astype(np.float32)

                    pairs = match_boxes([s["box"] for s in prev_fans], current_boxes)
                    for old_i, new_i in pairs:
                        old_pts, new_pts = tracked[old_i+1]
                        in_current = inside(new_pts, current_boxes[new_i])
                        old_pts, new_pts = old_pts[in_current], new_pts[in_current]
                        current_points[new_i] = new_pts
                        if len(old_pts) >= a.min_fan_points:
                            predicted = old_pts if camera is None else old_pts @ camera[:, :2].T + camera[:, 2]
                            residual = new_pts - predicted
                            mag = np.linalg.norm(residual, axis=1)
                            fan_results[new_i] = (len(old_pts), float(np.mean(mag >= a.flow_threshold)),
                                                  float(np.percentile(mag, 90)), old_pts, residual)
                        else:
                            fan_results[new_i] = (len(old_pts), None, None, old_pts,
                                                  np.empty((0, 2), np.float32))

                # Persist/replenish fan features. New fans are initialized here.
                for i, (box, conf) in enumerate(fan_dets):
                    pts = current_points.get(i, np.empty((0, 2), np.float32))
                    if frame_no % a.replenish_every == 0 or len(pts) < max(10, a.fan_features//3):
                        pts = add_new_points(gray, pts, box=box, limit=a.fan_features)
                    next_fans.append({"box": box, "points": pts})

                # Persistent background points, periodically replenished.
                if prev_gray is None:
                    bg_points = detect_points(gray, exclude=current_boxes, limit=a.background_features)
                else:
                    bg_points = new_bg
                    if frame_no % a.replenish_every == 0 or len(bg_points) < 60:
                        bg_points = add_new_points(gray, bg_points, exclude=current_boxes,
                                                   limit=a.background_features, min_distance=6)
                    else:
                        bg_points = bg_points[:a.background_features]

                flow_ms = (time.perf_counter()-t_flow)*1000
                total_ms = (time.perf_counter()-t_frame)*1000
                proc_fps = 1000/total_ms if total_ms else 0
                yolo_ms_list.append(yolo_ms); flow_ms_list.append(flow_ms); total_ms_list.append(total_ms)

                # Annotate every detected class.
                vis = frame.copy()
                for cid, conf, box in detections:
                    name = str(names.get(cid, cid))
                    color = ((0, 220, 0) if cid == fan_id else
                             (255, 150, 0) if cid == person_id else
                             (0, 220, 255) if cid == light_id else (180, 180, 180))
                    x1,y1,x2,y2 = box
                    cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(vis, f"{name} {conf:.2f}", (x1,max(18,y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                for i, result in fan_results.items():
                    n, score, p90, old_pts, residual = result
                    box = current_boxes[i]
                    label = f"fan flow: insufficient tracks ({n})" if score is None else f"moving={score:.2f} p90={p90:.1f}px"
                    cv2.putText(vis, label, (box[0], min(h-8,box[3]+18)),
                                cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,0),1,cv2.LINE_AA)
                    for p, v in zip(old_pts, residual):
                        if np.linalg.norm(v) >= a.flow_threshold:
                            p1 = tuple(np.round(p).astype(int)); p2 = tuple(np.round(p+v).astype(int))
                            cv2.arrowedLine(vis,p1,p2,(0,0,255),1,tipLength=.25)

                camera_label = "camera compensated" if camera is not None else "camera compensation unavailable"
                cv2.putText(vis, f"{camera_label} | YOLO {yolo_ms:.1f}ms | FLOW {flow_ms:.1f}ms | TOTAL {total_ms:.1f}ms ({proc_fps:.1f} FPS)",
                            (10,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,0),1,cv2.LINE_AA)
                cv2.putText(vis, f"people={person_count} lights={light_count} fans={len(fan_dets)}",
                            (10,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA)

                if writer: writer.write(vis)
                if a.show:
                    cv2.imshow("CEWD recorded video test", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"): break

                common = dict(frame=absolute_frame, time_s=round(time_s,4),
                              yolo_ms=round(yolo_ms,3), flow_ms=round(flow_ms,3),
                              total_ms=round(total_ms,3), processing_fps=round(proc_fps,3),
                              background_tracks=bg_count, background_inliers=bg_inliers,
                              camera_compensated=int(camera is not None),
                              person_count=person_count, light_count=light_count)
                if fan_dets:
                    for i, (_, conf) in enumerate(fan_dets):
                        n, score, p90, _, _ = fan_results.get(i,(0,None,None,None,None))
                        cw.writerow({**common,"fan_index":i,"fan_conf":round(conf,4),
                                     "fan_points":n,"moving_fraction":"" if score is None else round(score,4),
                                     "flow_p90_px":"" if p90 is None else round(p90,3)})
                else:
                    cw.writerow({**common,"fan_index":"","fan_conf":"","fan_points":"",
                                 "moving_fraction":"","flow_p90_px":""})

                prev_gray, prev_fans = gray, next_fans
                frame_no += 1
                if frame_no % 100 == 0:
                    print(f"[INFO] {frame_no} frames | {proc_fps:.1f} FPS | YOLO {yolo_ms:.1f} ms | flow {flow_ms:.1f} ms")
    finally:
        cap.release()
        if writer: writer.release()
        if a.show: cv2.destroyAllWindows()

    elapsed = time.perf_counter()-started
    if not frame_no: raise SystemExit("No frames processed.")
    def summary_stats(x):
        x = np.asarray(x, dtype=float)
        return {"mean_ms":float(x.mean()),"median_ms":float(np.median(x)),
                "p95_ms":float(np.percentile(x,95))}
    summary = {
        "video":str(video),"model":str(weights),"device":device,
        "gpu":torch.cuda.get_device_name(0) if cuda else None,"fp16":half,
        "source_fps":fps,"resolution":[w,h],"frames_processed":frame_no,
        "wall_time_s":elapsed,"overall_processing_fps":frame_no/elapsed,
        "yolo":summary_stats(yolo_ms_list),"optical_flow":summary_stats(flow_ms_list),
        "total_frame_time":summary_stats(total_ms_list),
        "csv":str(csv_path),"annotated_video":None if a.no_video else str(video_path),
        "note":"Offline test: YOLO runs on every decoded source frame. This does not simulate live-camera frame dropping/latency."
    }
    summary_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\n===== CEWD BENCHMARK =====")
    print(f"Frames: {frame_no} | source FPS: {fps:.2f}")
    print(f"Overall processing FPS: {summary['overall_processing_fps']:.2f}")
    print(f"YOLO mean: {summary['yolo']['mean_ms']:.2f} ms")
    print(f"Optical flow mean: {summary['optical_flow']['mean_ms']:.2f} ms")
    print(f"Total mean/frame: {summary['total_frame_time']['mean_ms']:.2f} ms")
    print(f"CSV: {csv_path}")
    if not a.no_video: print(f"Annotated video: {video_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
