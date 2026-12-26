#!/usr/bin/env python3
"""
CEWD worker: video in -> person / light_on (YOLO, once per second) + fan state (fan_motion.py,
every frame, fixed strips) -> decision engine -> database + snapshots + alert clips.

  py worker.py --video "D:\\dataSet\\clip.mp4" --speed 4 --reset-db

Time base is the VIDEO clock (not the wall clock), so a recorded clip can be replayed.
Swap the video file for a camera stream later; nothing else changes.
"""
import argparse
import json
import os
import time
from collections import deque
from datetime import datetime, timedelta

import cv2
import numpy as np
import yaml

import fan_motion as fm
from decision import DecisionEngine
from store import Store

COL = {"ALERT": (0, 0, 200), "CANDIDATE": (0, 140, 255), "NORMAL": (0, 140, 0),
       "EMPTY_OFF": (90, 90, 90), "UNKNOWN": (0, 200, 200), "WARMUP": (120, 120, 120)}
FAN_COL = {"ON": (0, 255, 0), "OFF": (0, 0, 255), "UNKNOWN": (0, 255, 255)}


def annotate(frame, persons, lights, rois, fan_states, status, label):
    for x1, y1, x2, y2, c in persons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(frame, f"person {c:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for x1, y1, x2, y2, c in lights:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(frame, f"light_on {c:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    for i, (x1, y1, x2, y2) in enumerate(rois):
        st = fan_states[i]
        cv2.rectangle(frame, (x1, y1), (x2, y2), FAN_COL.get(st, (0, 255, 255)), 2)
        cv2.putText(frame, f"fan{i} {st}", (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, FAN_COL.get(st, (0, 255, 255)), 2)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), COL.get(status, (0, 0, 0)), -1)
    cv2.putText(frame, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return frame


def write_live(img, path):
    """Write the live frame for the dashboard. On Windows another program (antivirus, OneDrive,
    an image viewer, the dashboard) can briefly lock the file, so retry, then fall back to a
    direct write, and never let this crash the worker."""
    tmp = path.replace(".jpg", "_tmp.jpg")
    try:
        cv2.imwrite(tmp, img)
        for _ in range(10):
            try:
                os.replace(tmp, path)          # atomic: the dashboard never sees half a file
                return True
            except PermissionError:
                time.sleep(0.05)
        cv2.imwrite(path, img)                 # fallback: direct write
        return True
    except Exception as e:                     # live view is optional; detection must go on
        if not getattr(write_live, "warned", False):
            print(f"[WARN] could not write live frame ({e}); dashboard live image may be stale.")
            write_live.warned = True
        return False


def save_gif(frames, path, fps):
    from PIL import Image
    imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--start", type=float, default=0.0, help="start time in the video (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = to end)")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="replay speed (1 = real time, 4 = 4x). 0 = as fast as possible")
    ap.add_argument("--reset-db", action="store_true", help="clear old records and alerts first")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    dcfg, ycfg, room = cfg["decision"], cfg["yolo"], cfg["room"]
    tick = dcfg["tick_s"]
    P = cfg["paths"]
    for d in (os.path.dirname(P["live_frame"]), P["snapshots"], P["clips"]):
        os.makedirs(d, exist_ok=True)

    # ---- model ---------------------------------------------------------------------------
    from ultralytics import YOLO                   # imported here so tests can mock it
    model = YOLO(ycfg["model"])
    ids = {n.casefold(): i for i, n in model.names.items()}
    if "person" not in ids or "light_on" not in ids:
        raise SystemExit(f"Model classes {model.names} must contain 'person' and 'light_on'.")
    PID, LID = ids["person"], ids["light_on"]
    min_conf = min(ycfg["person_conf"], ycfg["light_conf"])

    # ---- video, fan strips, frozen fan thresholds -----------------------------------------
    cap, fps = fm.open_video(a.video, a.start)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    th = json.load(open(cfg["fan"]["thresholds"]))
    fan_cfg = th["cfg"]
    fthr = {int(k): v for k, v in th["fans"].items()}
    rois, ref, _ = fm.load_rois(cfg["fan"]["rois"], w, h, fan_cfg.get("roi_mode", "strip"))
    if abs(fps - th["fps"]) / th["fps"] > 0.05:
        print(f"[WARN] video fps {fps:.2f} differs from calibration fps {th['fps']:.2f}; "
              "fan thresholds may not transfer.")
    n_fans = len(rois)
    usable = [fthr[i].get("usable", True) for i in range(n_fans)]
    analyzer = fm.MotionAnalyzer(rois, ref, fps, fan_cfg)
    machines = [fm.FanState(fthr[i]["t_on"], fthr[i]["t_off"], fan_cfg["persist"]) for i in range(n_fans)]
    fan_states = ["UNKNOWN"] * n_fans
    print(f"[INFO] {n_fans} fan strips, usable={usable}")

    # ---- storage / engine ----------------------------------------------------------------
    db = Store(P["db"], tick_s=tick)
    if a.reset_db:
        db.reset()
    engine = DecisionEngine(dcfg, tick)
    base = datetime.fromisoformat(cfg["video_start_datetime"]) if cfg.get("video_start_datetime") else datetime.now()
    tick_frames = max(1, int(round(fps * tick)))
    clip_stride = max(1, int(round(fps / cfg["clips"]["fps"])))
    ring = deque(maxlen=int(cfg["clips"]["pre_roll_s"] * cfg["clips"]["fps"]))
    cw = cfg["clips"]["width"]

    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    n_max = int((a.duration if a.duration > 0 else total / fps - a.start) * fps)
    persons, lights, status, label = [], [], "WARMUP", "starting"
    current_alert, wall0, f_idx, n_alerts = None, time.time(), 0, 0

    while f_idx < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        f_idx += 1
        t_video = a.start + f_idx / fps

        # fan motion (every frame, no YOLO)
        res = analyzer.update(frame)
        if res is not None:
            for i, fr in enumerate(res["fans"]):
                fan_states[i] = machines[i].update(fr["scores"][fthr[i]["feature"]])
        fan_room = fm.room_state(fan_states, usable)

        if f_idx % tick_frames == 0:                       # ---- one decision per tick ----
            r = model.predict(frame, conf=min_conf, imgsz=ycfg["imgsz"], verbose=False)[0]
            persons, lights = [], []
            for b in r.boxes:
                cls, conf = int(b.cls[0]), float(b.conf[0])
                x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].cpu().numpy().tolist()]
                if cls == PID and conf >= ycfg["person_conf"]:
                    persons.append((x1, y1, x2, y2, conf))
                elif cls == LID and conf >= ycfg["light_conf"]:
                    lights.append((x1, y1, x2, y2, conf))
            out = engine.step(len(persons), len(lights), fan_room)
            status = out["status"]
            ts = (base + timedelta(seconds=t_video)).strftime("%Y-%m-%d %H:%M:%S")
            label = (f"{status} | persons {len(persons)} | fan {out['fan_state']} | "
                     f"light {out['light_state']}")

            if out["event"] == "open":
                n_alerts += 1
                current_alert = db.open_alert(room, ts, t_video, out["reasons"])
                snap_img = annotate(frame.copy(), persons, lights, rois, fan_states, status, label)
                snap = os.path.join(P["snapshots"], f"alert_{current_alert}.jpg")
                cv2.imwrite(snap, snap_img)
                clip = os.path.join(P["clips"], f"alert_{current_alert}.gif")
                if ring:
                    save_gif(list(ring), clip, cfg["clips"]["fps"])
                else:
                    clip = None
                db.set_alert_media(current_alert, snap, clip)
                print(f"[ALERT] opened #{current_alert} at {ts} ({','.join(out['reasons'])})")

            db.add_record({"ts": ts, "video_t": round(t_video, 2), "room": room,
                           "person_count": len(persons), "occupied": out["occupied"],
                           "light_state": out["light_state"], "fan_state": out["fan_state"],
                           "fan_detail": json.dumps(fan_states), "status": status,
                           "candidate_s": out["candidate_s"], "alert_id": current_alert})

            if out["event"] == "close":
                db.close_alert(current_alert, ts, t_video, out["close_reason"])
                print(f"[ALERT] closed #{current_alert} at {ts} ({out['close_reason']})")
                current_alert = None

            live = annotate(frame.copy(), persons, lights, rois, fan_states, status, label)
            write_live(live, P["live_frame"])

            if a.speed > 0:                                # pace the replay
                ahead = wall0 + (t_video - a.start) / a.speed - time.time()
                if ahead > 0:
                    time.sleep(ahead)
            if int(t_video) % 60 == 0:
                print(f"[INFO] t={t_video:6.1f}s  {label}")

        if f_idx % clip_stride == 0:                       # pre-roll buffer for alert clips
            small = annotate(frame.copy(), persons, lights, rois, fan_states, status, label)
            ring.append(cv2.resize(small, (cw, int(h * cw / w))))

    if current_alert is not None:
        db.close_alert(current_alert, ts, t_video, "video_ended")
    cap.release()
    print(f"[DONE] {f_idx} frames, {n_alerts} alert(s). Database: {P['db']}")


if __name__ == "__main__":
    main()