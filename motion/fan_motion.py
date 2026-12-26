#!/usr/bin/env python3
"""
CEWD - Fan motion detection, Method 1 (refined frame differencing).

What changed compared with method1.py
-------------------------------------
1. YOLO is used ONLY to locate the fans (sparse frames, once).  Boxes are merged
   into stable per-fan ROIs.  Motion is then measured on native-fps frames.
2. Score = fraction of changed pixels inside the fan ROI MINUS the same fraction
   on a static reference patch (cancels exposure, tube flicker, compression).
3. Several frame gaps (default 1, 2, 5) + a window median, to reduce aliasing.
4. A fan changes state only after `persist` consecutive windows (hysteresis).
5. Thresholds are FITTED from labelled segments, then tested on other segments.
6. Per-fan reliability: fans whose held-out AUC is low are marked unusable and
   are ignored in the room-level decision.

Commands
--------
  rois      find fan ROIs with YOLO and save rois.json (+ preview image)
  evaluate  score the video against the S1..S7 timeline, fit thresholds, report
  run       apply frozen thresholds, write annotated video + csv + room state

Windows paths: pass them in quotes, e.g.  --video "D:\\dataSet\\clip.mp4"
"""
import argparse
import csv
import json
import os
import sys
from collections import deque

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Defaults
# ----------------------------------------------------------------------------
CFG = dict(
    gaps=[1, 2, 5],       # frame gaps used for differencing (in frames)
    pix_thr=15,           # grey-level change counted as "changed pixel"
    blur=5,               # Gaussian blur kernel (odd)
    win_s=2.0,            # window length in seconds
    hop_s=1.0,            # one decision step per hop
    persist=3,            # consecutive windows needed to change state
    hysteresis=0.8,       # t_off = hysteresis * t_on
    min_auc=0.90,         # fans below this held-out AUC are marked unusable
    margin_s=8.0,         # ignore windows this close to a segment boundary
    roi_mode="strip",     # "strip" = thin band along the blades, "box" = full YOLO box
    feature="auto",       # "auto" (best on calibration AUC), "diff", "profile" or "tstd"
)
FEATURES = ["diff", "profile", "tstd"]

# (name, start_s, end_s, fan_on)   -- ground truth timeline of your recording
DEFAULT_SEGMENTS = [
    ["S1", 0, 75, 1],
    ["S2", 75, 162, 1],
    ["S3", 162, 252, 1],
    ["S4", 252, 275, 1],
    ["S5", 275, 385, 0],
    ["S6", 385, 430, 1],
    ["S7", 430, 1e9, 0],
]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def open_video(path, start_s=0.0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise SystemExit("Invalid video FPS.")
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    return cap, fps


def clamp_box(box, w, h):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return (max(0, min(x1, w - 1)), max(0, min(y1, h - 1)),
            max(1, min(x2, w)), max(1, min(y2, h)))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def auc_score(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def youden_threshold(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    best_t, best_j = None, -1.0
    for t in np.unique(s):
        j = (pos >= t).mean() - (neg >= t).mean()
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t, float(best_j)


def fit_thresholds(on_scores, off_scores, hysteresis):
    """Place the ON/OFF thresholds in the MIDDLE of the gap between the two
    calibration distributions (not at the edge of the data), with a hysteresis band.
    Falls back to the Youden point when the distributions overlap."""
    on_lo = float(np.percentile(on_scores, 5))
    off_hi = float(np.percentile(off_scores, 95))
    gap = on_lo - off_hi
    if gap > 0:
        t_off = off_hi + 0.35 * gap
        t_on = off_hi + 0.65 * gap
        return t_on, t_off, True
    scores = list(on_scores) + list(off_scores)
    labels = [1] * len(on_scores) + [0] * len(off_scores)
    t, _ = youden_threshold(scores, labels)
    return t, hysteresis * t, False


def segment_of(t, segs):
    for name, a, b, lab in segs:
        if a <= t < b:
            lab = int(lab)
            return name, (None if lab < 0 else lab)      # label -1 = excluded (e.g. fan coasting down)
    return None, None


def near_boundary(t, segs, margin):
    return any(abs(t - s[1]) < margin for s in segs[1:])


# ----------------------------------------------------------------------------
# Motion analysis core
# ----------------------------------------------------------------------------
class MotionAnalyzer:
    """Feeds on frames, returns one result dict per hop once the window is full.

    Three motion features are computed for every ROI (fan ROIs and the reference):
      diff    fraction of pixels changed between frames `gap` apart (max over gaps)
      profile temporal std of the ROI's row-averaged intensity profile (1-D line sensor);
              averaging over the band height cuts noise and keeps the blade signal along x
      tstd    mean per-pixel temporal std over the window
    Each fan score = feature(fan) - feature(reference), clamped at 0.
    """

    def __init__(self, rois, ref_roi, fps, cfg):
        self.rois, self.ref, self.cfg = rois, ref_roi, cfg
        self.gaps = list(cfg["gaps"])
        self.win_n = max(2, int(round(cfg["win_s"] * fps)))
        self.hop_n = max(1, int(round(cfg["hop_s"] * fps)))
        self.fps = fps
        k = int(cfg["blur"]) | 1
        self.k = (k, k)
        self.hist = deque(maxlen=max(max(self.gaps) + 1, self.win_n))
        n = len(rois) + 1                                # fans + reference
        self.win = {g: [deque(maxlen=self.win_n) for _ in range(n)] for g in self.gaps}
        self.n_seen = 0
        self.warm = max(self.gaps) + self.win_n

    def _crop(self, gray, box):
        x1, y1, x2, y2 = box
        return cv2.GaussianBlur(gray[y1:y2, x1:x2], self.k, 0)

    def update(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cur = [self._crop(gray, b) for b in self.rois] + [self._crop(gray, self.ref)]
        self.hist.append(cur)
        self.n_seen += 1
        thr = self.cfg["pix_thr"]
        for g in self.gaps:
            if len(self.hist) > g:
                past = self.hist[-1 - g]
                for i, (c, p) in enumerate(zip(cur, past)):
                    self.win[g][i].append(float((cv2.absdiff(c, p) > thr).mean()))
        if self.n_seen < self.warm or (self.n_seen - self.warm) % self.hop_n != 0:
            return None
        return self._result(cur)

    def _result(self, cur):
        n_roi = len(self.rois)
        frames = list(self.hist)[-self.win_n:]
        feat = {}                                        # feat[name][i]
        # diff
        med = {g: [float(np.median(self.win[g][i])) for i in range(n_roi + 1)] for g in self.gaps}
        feat["diff"] = [max(max(0.0, med[g][i] - med[g][n_roi]) for g in self.gaps) for i in range(n_roi)]
        per_gap = [{g: max(0.0, med[g][i] - med[g][n_roi]) for g in self.gaps} for i in range(n_roi)]
        # profile and tstd
        tstd_v, prof_v = [], []
        for i in range(n_roi + 1):
            arr = np.stack([f[i] for f in frames]).astype(np.float32)   # T, h, w
            tstd_v.append(float(arr.std(axis=0).mean()))
            prof_v.append(float(arr.mean(axis=1).std(axis=0).mean()))
        feat["tstd"] = [max(0.0, tstd_v[i] - tstd_v[n_roi]) for i in range(n_roi)]
        feat["profile"] = [max(0.0, prof_v[i] - prof_v[n_roi]) for i in range(n_roi)]
        out = {"ref_fraction": float(np.mean([med[g][n_roi] for g in self.gaps])), "fans": []}
        for i in range(n_roi):
            out["fans"].append({"scores": {f: feat[f][i] for f in FEATURES},
                                "per_gap": per_gap[i],
                                "sharpness": float(cv2.Laplacian(cur[i], cv2.CV_64F).var())})
        return out


class FanState:
    """Persistence + hysteresis state machine for one fan."""

    def __init__(self, t_on, t_off, persist):
        self.t_on, self.t_off, self.persist = t_on, t_off, persist
        self.state, self.on_n, self.off_n = "UNKNOWN", 0, 0

    def update(self, score):
        if score >= self.t_on:
            self.on_n, self.off_n = self.on_n + 1, 0
        elif score <= self.t_off:
            self.off_n, self.on_n = self.off_n + 1, 0
        else:
            self.on_n = self.off_n = 0          # in the band: keep state
        if self.on_n >= self.persist:
            self.state = "ON"
        elif self.off_n >= self.persist:
            self.state = "OFF"
        return self.state


def room_state(states, usable):
    use = [s for s, u in zip(states, usable) if u]
    if not use:
        return "UNKNOWN"
    if any(s == "ON" for s in use):
        return "ON"
    if all(s == "OFF" for s in use):
        return "OFF"
    return "UNKNOWN"


# ----------------------------------------------------------------------------
# Command: rois  (YOLO used here only, on sparse frames)
# ----------------------------------------------------------------------------
def auto_reference(frames, rois, w, h):
    """Heuristic: the flattest patch just below the fan band. Check the preview!"""
    pw, ph = int(0.12 * w), int(0.10 * h)
    y_low = max(r[3] for r in rois)
    ys = range(min(h - ph - 1, y_low + 10), min(h - ph, int(y_low + 0.25 * h)), 40)
    best, best_cost = None, 1e18
    for y in ys:
        for x in range(0, w - pw, 40):
            cand = (x, y, x + pw, y + ph)
            if any(iou(cand, r) > 0 for r in rois):
                continue
            cost = 0.0
            for f in frames:
                g = cv2.cvtColor(f[y:y + ph, x:x + pw], cv2.COLOR_BGR2GRAY)
                cost += (np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()
                         + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
            if cost < best_cost:
                best, best_cost = cand, cost
    return best


def auto_strip(samples, box, min_h=8):
    """Heuristic: edge-on blades are the DARKEST rows of the box (brown on a white ceiling).
    Average the grey rows over sampled frames, find the darkest run of rows. Check the preview!"""
    x1, y1, x2, y2 = box
    rows = []
    for fr in samples:
        g = cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        rows.append(g.mean(axis=1))
    p = np.mean(rows, axis=0)
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 5), 0).ravel()
    lo, med = float(p.min()), float(np.median(p))
    if med - lo < 5:
        return None                                   # no clear dark band
    keep = set(np.where(p < lo + 0.5 * (med - lo))[0].tolist())
    a = b = int(p.argmin())
    while a - 1 in keep:
        a -= 1
    while b + 1 in keep:
        b += 1
    a, b = a - 3, b + 3                               # small safety margin
    if b - a + 1 < min_h:
        c = (a + b) // 2
        a, b = c - min_h // 2, c + min_h // 2
    a, b = max(0, a), min(y2 - y1 - 1, b)
    return (x1, y1 + a, x2, y1 + b + 1)


def draw_strip(sample, box, idx):
    """Let the user draw a THIN band over the blade strip on a zoomed crop."""
    h, w = sample.shape[:2]
    x1, y1, x2, y2 = box
    pad = int(0.1 * (y2 - y1)) + 5
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    crop = sample[Y1:Y2, X1:X2]
    sc = max(1.0, 1100.0 / crop.shape[1])
    big = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    r = cv2.selectROI(f"fan {idx}: draw a THIN band over the blade strip, ENTER accept, c skip", big)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        return None
    return clamp_box((X1 + r[0] / sc, Y1 + r[1] / sc, X1 + (r[0] + r[2]) / sc, Y1 + (r[1] + r[3]) / sc), w, h)


def cmd_rois(a):
    from ultralytics import YOLO          # imported here so other commands need no model
    model = YOLO(a.model)
    fan_ids = [i for i, n in model.names.items() if n.casefold() == a.fan_class.casefold()]
    if not fan_ids:
        raise SystemExit(f"Class '{a.fan_class}' not in model.names = {model.names}")
    fan_id = fan_ids[0]
    print(f"[INFO] fan class id = {fan_id} (looked up by name)")

    cap, fps = open_video(a.video, a.start)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end_s = a.start + a.duration if a.duration > 0 else total / fps
    step = int(a.every * fps)

    samples, boxes_all = [], []
    t = a.start
    while t < end_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            break
        samples.append(fr)
        res = model.predict(fr, conf=a.conf, verbose=False)[0]
        boxes_all.append([(tuple(b.xyxy[0].cpu().numpy().tolist()), float(b.conf[0]))
                          for b in res.boxes if int(b.cls[0]) == fan_id])
        t += a.every
    cap.release()
    n_samples = len(samples)
    if n_samples == 0:
        raise SystemExit("No frames sampled.")

    clusters = []          # each: {"boxes": [...], "confs": [...], "frames": set()}
    for si, dets in enumerate(boxes_all):
        for box, conf in dets:
            best, best_iou = None, 0.0
            for c in clusters:
                v = iou(box, tuple(np.median(np.array(c["boxes"]), axis=0)))
                if v > best_iou:
                    best, best_iou = c, v
            if best is not None and best_iou >= a.merge_iou:
                best["boxes"].append(box); best["confs"].append(conf); best["frames"].add(si)
            else:
                clusters.append({"boxes": [box], "confs": [conf], "frames": {si}})

    fans = []
    for c in clusters:
        frac = len(c["frames"]) / n_samples
        if frac < a.min_frac:
            continue
        med = np.median(np.array(c["boxes"]), axis=0)
        box = clamp_box(med, w, h)
        fans.append({"box": list(box), "seen_fraction": round(frac, 3),
                     "mean_conf": round(float(np.mean(c["confs"])), 3)})
    fans.sort(key=lambda f: (f["box"][0], f["box"][1]))
    for i, f in enumerate(fans):
        f["id"] = i
    if not fans:
        raise SystemExit("No stable fan ROI found. Lower --min-frac or --conf.")

    for f in fans:
        if a.draw_strips:
            st = draw_strip(samples[0], tuple(f["box"]), f["id"])
        elif a.auto_strip:
            st = auto_strip(samples[:: max(1, n_samples // 8)], tuple(f["box"]))
        else:
            st = None
        f["strip"] = list(st) if st else None
        print(f"[INFO] fan {f['id']} strip = {f['strip']}")
    rois = [tuple(f["box"]) for f in fans]
    if a.ref:
        ref = clamp_box([int(v) for v in a.ref.split(",")], w, h)
    elif a.select_ref:
        r = cv2.selectROI("Select a STATIC reference patch (wall), ENTER to accept", samples[0])
        cv2.destroyAllWindows()
        ref = clamp_box((r[0], r[1], r[0] + r[2], r[1] + r[3]), w, h)
    else:
        ref = auto_reference(samples[:: max(1, n_samples // 8)], rois, w, h)
        if ref is None:
            raise SystemExit("Auto reference failed. Use --ref or --select-ref.")
    print(f"[INFO] reference ROI = {ref}")

    overlaps = [(i, j, round(iou(rois[i], rois[j]), 2))
                for i in range(len(rois)) for j in range(i + 1, len(rois))
                if iou(rois[i], rois[j]) > 0.05]
    if overlaps:
        print("[WARN] overlapping fan ROIs (blades of one fan may leak into another):", overlaps)

    prev = samples[0].copy()
    for f in fans:
        x1, y1, x2, y2 = f["box"]
        cv2.rectangle(prev, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(prev, f"fan {f['id']}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    for f in fans:
        if f.get("strip"):
            sx1, sy1, sx2, sy2 = f["strip"]
            cv2.rectangle(prev, (sx1, sy1), (sx2, sy2), (0, 255, 255), 2)
    cv2.rectangle(prev, ref[:2], ref[2:], (0, 165, 255), 2)
    cv2.putText(prev, "reference", (ref[0], max(20, ref[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    out_dir = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "rois_preview.jpg"), prev)
    json.dump({"frame_size": [w, h], "fans": fans, "reference": list(ref),
               "overlaps": overlaps}, open(a.out, "w"), indent=2)
    print(f"[OK] {len(fans)} fan ROI(s) saved to {a.out}. CHECK rois_preview.jpg and edit the "
          "json by hand if a box is wrong.")


# ----------------------------------------------------------------------------
# Shared video pass
# ----------------------------------------------------------------------------
def load_rois(path, frame_w, frame_h, roi_mode="strip"):
    d = json.load(open(path))
    rois = []
    for f in d["fans"]:
        if roi_mode == "strip":
            if not f.get("strip"):
                raise SystemExit(f"Fan {f['id']} has no 'strip'. Re-run `rois` with --draw-strips "
                                 "or --auto-strip, add it to rois.json by hand, or use --roi-mode box.")
            rois.append(clamp_box(f["strip"], frame_w, frame_h))
        else:
            rois.append(clamp_box(f["box"], frame_w, frame_h))
    ref = clamp_box(d["reference"], frame_w, frame_h)
    return rois, ref, d


def video_pass(a, rois, ref, cfg, thresholds=None, writer_path=None):
    cap, fps = open_video(a.video, a.start)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    n_max = int((a.duration if a.duration > 0 else total / fps - a.start) * fps)
    an = MotionAnalyzer(rois, ref, fps, cfg)
    machines = None
    if thresholds:
        machines = [FanState(thresholds[i]["t_on"], thresholds[i]["t_off"], cfg["persist"])
                    for i in range(len(rois))]
    writer = None
    if writer_path:
        os.makedirs(os.path.dirname(os.path.abspath(writer_path)), exist_ok=True)
        writer = cv2.VideoWriter(writer_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rows, last = [], None
    f_idx = 0
    while f_idx < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        res = an.update(frame)
        t_end = a.start + (f_idx + 1) / fps
        if res is not None:
            t_c = t_end - cfg["win_s"] / 2
            states = []
            for i, fr in enumerate(res["fans"]):
                feat = thresholds[i]["feature"] if thresholds else cfg.get("feature_default", "diff")
                sc = fr["scores"][feat]
                st = machines[i].update(sc) if machines else ""
                states.append(st)
                fr["score"] = sc
                rows.append({"time": round(t_c, 2), "fan": i, "score": sc, "feature": feat,
                             "ref_fraction": res["ref_fraction"], "sharpness": fr["sharpness"],
                             **{f"score_{f}": fr["scores"][f] for f in FEATURES},
                             **{f"gap{g}": fr["per_gap"][g] for g in cfg["gaps"]},
                             "state": st})
            last = (res, states)
        if writer is not None:
            draw(frame, rois, ref, last, thresholds)
            writer.write(frame)
        f_idx += 1
        if f_idx % 500 == 0:
            print(f"[INFO] {f_idx}/{n_max} frames")
    cap.release()
    if writer is not None:
        writer.release()
    return rows, fps


def draw(frame, rois, ref, last, thresholds):
    cv2.rectangle(frame, ref[:2], ref[2:], (0, 165, 255), 1)
    for i, (x1, y1, x2, y2) in enumerate(rois):
        if last is None:
            col, txt = (0, 255, 255), f"fan {i}: collecting"
        else:
            res, states = last
            st = states[i] or "?"
            col = {"ON": (0, 255, 0), "OFF": (0, 0, 255)}.get(st, (0, 255, 255))
            txt = f"fan {i}: {st} s={res['fans'][i]['score']:.3f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, txt, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    if last is not None and thresholds:
        use = [thresholds[i].get("usable", True) for i in range(len(rois))]
        rs = room_state(last[1], use)
        cv2.putText(frame, f"ROOM FAN: {rs}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0) if rs == "ON" else (0, 0, 255) if rs == "OFF" else (0, 255, 255), 3)


# ----------------------------------------------------------------------------
# Command: evaluate
# ----------------------------------------------------------------------------
def cmd_evaluate(a):
    cfg = dict(CFG)
    cfg["roi_mode"] = a.roi_mode
    cfg["feature"] = a.feature
    cfg["feature_default"] = "diff"
    segs = json.load(open(a.gt)) if a.gt else DEFAULT_SEGMENTS
    calib = set(s.strip() for s in a.calib.split(","))
    cap = cv2.VideoCapture(a.video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    rois, ref, _ = load_rois(a.rois, w, h, cfg["roi_mode"])
    rows, fps = video_pass(a, rois, ref, cfg)
    os.makedirs(a.out, exist_ok=True)

    for r in rows:
        name, lab = segment_of(r["time"], segs)
        r["segment"], r["gt_fan_on"] = name, lab
        if (lab is None or near_boundary(r["time"], segs, cfg["margin_s"])
                or r["time"] < a.start + cfg["margin_s"]):          # warm-up of the window/state machine
            r["set"] = "margin"
        else:
            r["set"] = "calib" if name in calib else "heldout"

    thresholds, metrics, table = {}, {}, {}
    for i in range(len(rois)):
        fr = [r for r in rows if r["fan"] == i]
        cal = [r for r in fr if r["set"] == "calib"]
        held = [r for r in fr if r["set"] == "heldout"]
        ys = [r["gt_fan_on"] for r in cal]
        if len(set(ys)) < 2:
            raise SystemExit(f"Calibration segments {sorted(calib)} must contain both ON and "
                             f"OFF windows (fan {i}).")
        # AUC of every feature (comparison table); the feature is CHOSEN on calibration AUC only
        table[i] = {}
        for f in FEATURES:
            table[i][f] = {
                "auc_calib": auc_score([r[f"score_{f}"] for r in cal], ys),
                "auc_heldout": (auc_score([r[f"score_{f}"] for r in held], [r["gt_fan_on"] for r in held])
                                if held else float("nan"))}
        if cfg["feature"] == "auto":
            feat = max(FEATURES, key=lambda f: table[i][f]["auc_calib"])
        else:
            feat = cfg["feature"]
        for r in fr:
            r["score"], r["feature"] = r[f"score_{feat}"], feat
        on_s = [r["score"] for r in cal if r["gt_fan_on"] == 1]
        off_s = [r["score"] for r in cal if r["gt_fan_on"] == 0]
        t_on, t_off, separable = fit_thresholds(on_s, off_s, cfg["hysteresis"])
        if not separable:
            print(f"[WARN] fan {i}: ON and OFF calibration scores overlap; threshold is a "
                  "compromise and this fan is probably unreliable.")
        auc_c = table[i][feat]["auc_calib"]
        auc_h = table[i][feat]["auc_heldout"]
        usable = bool(auc_h >= cfg["min_auc"]) if not np.isnan(auc_h) else False
        thresholds[i] = {"feature": feat, "t_on": t_on, "t_off": t_off, "auc_calib": auc_c,
                         "auc_heldout": auc_h, "separable_in_calib": separable, "usable": usable}

        fsm = FanState(t_on, t_off, cfg["persist"])
        for r in fr:
            r["state"] = fsm.update(r["score"])
        ok = sum(1 for r in held if r["state"] == ("ON" if r["gt_fan_on"] else "OFF"))
        unk = sum(1 for r in held if r["state"] == "UNKNOWN")
        metrics[i] = {"feature": feat, "windows_calib": len(cal), "windows_heldout": len(held),
                      "auc_calib": auc_c, "auc_heldout": auc_h,
                      "state_accuracy_heldout": ok / len(held) if held else float("nan"),
                      "unknown_fraction_heldout": unk / len(held) if held else float("nan"),
                      "t_on": t_on, "t_off": t_off, "usable": usable, "all_features": table[i]}

    use = [thresholds[i]["usable"] for i in range(len(rois))]
    times = sorted(set(r["time"] for r in rows))
    room_ok = room_n = 0
    for t in times:
        rs = [r for r in rows if r["time"] == t]
        if rs[0]["set"] != "heldout":
            continue
        st = room_state([next(x["state"] for x in rs if x["fan"] == i) for i in range(len(rois))], use)
        room_n += 1
        room_ok += int(st == ("ON" if rs[0]["gt_fan_on"] else "OFF"))
    metrics["room"] = {"windows_heldout": room_n,
                       "state_accuracy_heldout": room_ok / room_n if room_n else float("nan"),
                       "note": "uses only fans with usable=true"}

    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "scores.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    json.dump({"cfg": cfg, "fps": fps, "calib_segments": sorted(calib),
               "fans": thresholds}, open(os.path.join(a.out, "thresholds.json"), "w"), indent=2)
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)

    print(f"\n=== ROI mode: {cfg['roi_mode']} | calibrated on {sorted(calib)} | tested on all other segments ===")
    print("AUC per feature (calib / held-out):")
    for i in range(len(rois)):
        cells = "   ".join(f"{f}: {table[i][f]['auc_calib']:.3f}/{table[i][f]['auc_heldout']:.3f}" for f in FEATURES)
        print(f"  fan {i}: {cells}")
    print("Chosen feature (by calibration AUC) and held-out result:")
    for i in range(len(rois)):
        m = metrics[i]
        print(f"  fan {i}: feature={m['feature']:<8} AUC held-out={m['auc_heldout']:.3f}  "
              f"state acc={m['state_accuracy_heldout']:.3f}  unknown={m['unknown_fraction_heldout']:.3f}  "
              f"T_on={m['t_on']:.4f}  usable={m['usable']}")
    print(f"  ROOM : state acc on held-out windows = {metrics['room']['state_accuracy_heldout']:.3f}")
    print("NOTE: same room, camera and day. This is NOT proof of generalisation.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(rois), 1, figsize=(10, 2.6 * len(rois)), squeeze=False)
        for i in range(len(rois)):
            ax = axs[i][0]
            fr = [r for r in rows if r["fan"] == i]
            ax.plot([r["time"] for r in fr], [r["score"] for r in fr], lw=1, color="k")
            for name, s0, s1, lab in segs:
                ax.axvspan(s0, min(s1, fr[-1]["time"] + 1), alpha=0.12,
                           color="gray" if lab < 0 else "green" if lab else "red")
            ax.axhline(thresholds[i]["t_on"], color="g", ls="--", lw=1)
            ax.axhline(thresholds[i]["t_off"], color="r", ls="--", lw=1)
            ax.set_ylabel(f"fan {i} ({thresholds[i]['feature']})")
        axs[-1][0].set_xlabel("time (s)   green = fan ON, red = fan OFF (ground truth)")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "scores_plot.png"), dpi=130)
    except Exception as e:                       # plotting is optional
        print("[WARN] plot skipped:", e)


# ----------------------------------------------------------------------------
# Command: run
# ----------------------------------------------------------------------------
def cmd_run(a):
    th = json.load(open(a.thresholds))
    cfg = th["cfg"]
    thr = {int(k): v for k, v in th["fans"].items()}
    cap = cv2.VideoCapture(a.video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if abs(fps - th["fps"]) / th["fps"] > 0.05:
        print(f"[WARN] video fps {fps:.2f} differs from calibration fps {th['fps']:.2f}; "
              "frame gaps are in frames, so thresholds may not transfer.")
    rois, ref, _ = load_rois(a.rois, w, h, cfg.get("roi_mode", "strip"))
    os.makedirs(a.out, exist_ok=True)
    vpath = None if a.no_video else os.path.join(a.out, "fan_motion_result.mp4")
    rows, _ = video_pass(a, rois, ref, cfg, thresholds=thr, writer_path=vpath)
    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "fan_states.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    use = [thr[i].get("usable", True) for i in range(len(rois))]
    prev = None
    print("\nRoom fan state changes (time s -> state):")
    for t in sorted(set(r["time"] for r in rows)):
        rs = [r for r in rows if r["time"] == t]
        st = room_state([next(x["state"] for x in rs if x["fan"] == i) for i in range(len(rois))], use)
        if st != prev:
            print(f"  {t:8.2f} -> {st}")
            prev = st
    print("Saved:", a.out)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--video", required=True)
        s.add_argument("--start", type=float, default=0.0, help="start time (s)")
        s.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = to end)")

    r = sub.add_parser("rois"); common(r)
    r.add_argument("--model", required=True)
    r.add_argument("--fan-class", default="fan")
    r.add_argument("--conf", type=float, default=0.35)
    r.add_argument("--every", type=float, default=2.0, help="sample one frame every N seconds")
    r.add_argument("--merge-iou", type=float, default=0.5)
    r.add_argument("--min-frac", type=float, default=0.3, help="min fraction of samples a fan must appear in")
    r.add_argument("--ref", default=None, help="reference patch x1,y1,x2,y2")
    r.add_argument("--select-ref", action="store_true")
    r.add_argument("--draw-strips", action="store_true",
                   help="draw a thin band over each fan's blade strip (most reliable)")
    r.add_argument("--auto-strip", action="store_true",
                   help="guess the blade strip from the darkest rows (check the preview!)")
    r.add_argument("--out", default="fan_out/rois.json")
    r.set_defaults(fn=cmd_rois)

    e = sub.add_parser("evaluate"); common(e)
    e.add_argument("--rois", required=True)
    e.add_argument("--gt", default=None, help="json list of [name,start,end,fan_on]")
    e.add_argument("--calib", default="S2,S5", help="segments used to fit thresholds")
    e.add_argument("--roi-mode", choices=["strip", "box"], default="strip")
    e.add_argument("--feature", choices=["auto", "diff", "profile", "tstd"], default="auto")
    e.add_argument("--out", default="fan_out/eval")
    e.set_defaults(fn=cmd_evaluate)

    n = sub.add_parser("run"); common(n)
    n.add_argument("--rois", required=True)
    n.add_argument("--thresholds", required=True)
    n.add_argument("--no-video", action="store_true")
    n.add_argument("--out", default="fan_out/run")
    n.set_defaults(fn=cmd_run)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
