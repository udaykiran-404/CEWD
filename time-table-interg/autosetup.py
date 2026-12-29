"""
Start-up check of the fan ROIs: find the fans again with YOLO in the first seconds of video,
compare with the SAVED ROIs, and decide what to trust.

Outcomes
  CONFIRMED  every saved fan is found again (box IoU >= iou_ok) -> keep the saved (checked) ROIs
  PARTIAL    some saved fans are found -> keep those; the missing ones are disabled for this session
  ADJUSTED   none match, but the fan COUNT is the same -> new boxes; the saved strip SHAPE is mapped
             onto each new box; thresholds are paired left-to-right.  PROVISIONAL: not validated
  FAILED     nothing usable found -> fan state stays UNKNOWN

Thresholds are never re-learned here. In ADJUSTED mode they are reused unvalidated, so by default
the fan state stays UNKNOWN (no fan-based alerts) until an admin confirms the new ROIs.
"""
import cv2
import numpy as np

import fan_motion as fm


def collect_frames(video, start_s, setup_s, every_s, tracker=None):
    """Read one frame every `every_s` seconds from the first `setup_s` seconds.
    If a ViewTracker is given, frames are aligned to the calibration view first."""
    cap, fps = fm.open_video(video, start_s)
    frames, t = [], start_s
    while t < start_s + setup_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        if tracker is not None:
            fr, _ = tracker.update(fr, t)
        frames.append(fr)
        t += every_s
    cap.release()
    return frames


def cluster(boxes_all, n_samples, merge_iou=0.5, min_frac=0.4):
    """Merge per-frame fan boxes into stable boxes (median), dropping rare detections."""
    clusters = []
    for si, dets in enumerate(boxes_all):
        for box, conf in dets:
            best, best_iou = None, 0.0
            for c in clusters:
                v = fm.iou(box, tuple(np.median(np.array(c["boxes"]), axis=0)))
                if v > best_iou:
                    best, best_iou = c, v
            if best is not None and best_iou >= merge_iou:
                best["boxes"].append(box); best["confs"].append(conf); best["frames"].add(si)
            else:
                clusters.append({"boxes": [box], "confs": [conf], "frames": {si}})
    out = []
    for c in clusters:
        frac = len(c["frames"]) / max(1, n_samples)
        if frac >= min_frac:
            out.append({"box": tuple(int(round(v)) for v in np.median(np.array(c["boxes"]), axis=0)),
                        "seen_fraction": round(frac, 3), "mean_conf": round(float(np.mean(c["confs"])), 3)})
    out.sort(key=lambda f: (f["box"][0], f["box"][1]))
    return out


def detect_fresh(model, fan_id, frames, conf, imgsz, min_frac, merge_iou=0.5):
    boxes_all = []
    for fr in frames:
        r = model.predict(fr, conf=conf, imgsz=imgsz, verbose=False)[0]
        boxes_all.append([(tuple(b.xyxy[0].cpu().numpy().tolist()), float(b.conf[0]))
                          for b in r.boxes if int(b.cls[0]) == fan_id])
    return cluster(boxes_all, len(frames), merge_iou, min_frac)


def reconcile(saved_boxes, fresh_boxes, iou_ok=0.4):
    """Pure logic. Returns {"outcome", "pairs": {saved_index: fresh_index or None}, "ious"}."""
    n = len(saved_boxes)
    if not fresh_boxes:
        return {"outcome": "FAILED", "pairs": {i: None for i in range(n)}, "ious": {}}
    cand = []                                          # (iou, saved_i, fresh_j) over all pairs
    for i, sb in enumerate(saved_boxes):
        for j, fb in enumerate(fresh_boxes):
            v = fm.iou(tuple(sb), tuple(fb))
            if v >= iou_ok:
                cand.append((v, i, j))
    pairs, ious, used = {i: None for i in range(n)}, {}, set()
    for v, i, j in sorted(cand, reverse=True):         # greedy: best overlaps first, one-to-one
        if pairs[i] is None and j not in used:
            pairs[i], ious[i] = j, round(v, 2)
            used.add(j)
    matched = [i for i in range(n) if pairs[i] is not None]
    if len(matched) == n:
        return {"outcome": "CONFIRMED", "pairs": pairs, "ious": ious}
    if matched:
        return {"outcome": "PARTIAL", "pairs": pairs, "ious": ious}
    if len(fresh_boxes) == n:                          # nothing overlaps but same count: pair by x order
        order_s = sorted(range(n), key=lambda i: saved_boxes[i][0])
        order_f = sorted(range(n), key=lambda j: fresh_boxes[j][0])
        return {"outcome": "ADJUSTED", "pairs": dict(zip(order_s, order_f)), "ious": {}}
    return {"outcome": "FAILED", "pairs": pairs, "ious": {}}


def map_strip(saved_box, saved_strip, fresh_box):
    """Put the saved strip at the same RELATIVE place inside the fresh box."""
    sx1, sy1, sx2, sy2 = saved_box
    bw, bh = max(1, sx2 - sx1), max(1, sy2 - sy1)
    fx1, fy1, fx2, fy2 = fresh_box
    fw, fh = fx2 - fx1, fy2 - fy1
    return (fx1 + (saved_strip[0] - sx1) / bw * fw, fy1 + (saved_strip[1] - sy1) / bh * fh,
            fx1 + (saved_strip[2] - sx1) / bw * fw, fy1 + (saved_strip[3] - sy1) / bh * fh)


def adjust(saved_boxes, saved_strips, saved_ref, fresh_boxes, pairs, w, h):
    """New ROIs for the ADJUSTED case. The reference patch moves by the median box drift."""
    rois, drifts = [], []
    for i in range(len(saved_boxes)):
        fb = fresh_boxes[pairs[i]]
        rois.append(fm.clamp_box(map_strip(saved_boxes[i], saved_strips[i], fb), w, h))
        drifts.append(((fb[0] + fb[2]) / 2 - (saved_boxes[i][0] + saved_boxes[i][2]) / 2,
                       (fb[1] + fb[3]) / 2 - (saved_boxes[i][1] + saved_boxes[i][3]) / 2))
    dx, dy = np.median(np.array(drifts), axis=0)
    ref = fm.clamp_box((saved_ref[0] + dx, saved_ref[1] + dy, saved_ref[2] + dx, saved_ref[3] + dy), w, h)
    return rois, ref, (float(dx), float(dy))
