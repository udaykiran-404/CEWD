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
from camera_profiles import resolve_camera_profile, validate_profile_data
from decision import DecisionEngine
from store import Store
from view_tracker import ViewTracker

COL = {"ALERT": (0, 0, 200), "CANDIDATE": (0, 140, 255), "NORMAL": (0, 140, 0),
       "EMPTY_OFF": (90, 90, 90), "UNKNOWN": (0, 200, 200), "WARMUP": (120, 120, 120)}
FAN_COL = {"ON": (0, 255, 0), "OFF": (0, 0, 255), "UNKNOWN": (0, 255, 255)}


def annotate(frame, persons, lights, rois, fan_states, status, label, view_status="OK"):
    for x1, y1, x2, y2, c in persons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(frame, f"person {c:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for x1, y1, x2, y2, c in lights:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(frame, f"light_on {c:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    if view_status not in ("LOST", "VIEW_CHANGED"):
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
        if img.shape[1] > 960:
            scale = 960 / img.shape[1]
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        params = [cv2.IMWRITE_JPEG_QUALITY, 82]
        cv2.imwrite(tmp, img, params)
        for _ in range(10):
            try:
                os.replace(tmp, path)          # atomic: the dashboard never sees half a file
                return True
            except PermissionError:
                time.sleep(0.05)
        cv2.imwrite(path, img, params)          # fallback: direct write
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
    ap.add_argument("--camera-profile", help="use a configured camera profile instead of camera.active_profile")
    ap.add_argument("--start", type=float, default=0.0, help="start time in the video (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = to end)")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="replay speed (1 = real time, 4 = 4x). 0 = as fast as possible")
    ap.add_argument("--reset-db", action="store_true", help="clear old records and alerts first")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    dcfg, ycfg, room = cfg["decision"], cfg["yolo"], cfg["room"]
    profile = resolve_camera_profile(cfg, a.camera_profile)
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
    th = json.load(open(profile["thresholds"]))
    fan_cfg = th["cfg"]
    fthr = {int(k): v for k, v in th["fans"].items()}
    roi_data = json.load(open(profile["rois"]))
    n_profile_fans = validate_profile_data(roi_data, th, w, h)
    rois, ref, _ = fm.load_rois(profile["rois"], w, h, fan_cfg.get("roi_mode", "strip"))
    if len(rois) != n_profile_fans:
        raise ValueError(f"ROI profile '{profile['name']}' has inconsistent fan geometry.")
    stabilization = profile.get("stabilization") or {}
    tracker = None
    view_status = "NOT_CONFIGURED"
    if stabilization.get("enabled"):
        if not profile.get("reference"):
            raise ValueError(
                f"Camera profile '{profile['name']}' enables stabilization but has no reference image."
            )
        reference = cv2.imread(profile["reference"])
        if reference is None:
            raise ValueError(f"Could not read reference image: {profile['reference']}")
        if reference.shape[1] != w or reference.shape[0] != h:
            raise ValueError(
                f"Reference image for '{profile['name']}' must match stream size {w}x{h}."
            )
        boxes = [fan["box"] for fan in roi_data["fans"]]
        tracker = ViewTracker(
            reference, boxes,
            check_every_s=stabilization.get("check_every_s", 1),
            max_shift_px=stabilization.get("max_shift_px", 80),
            max_rot_deg=stabilization.get("max_rot_deg", 5),
            max_zoom=stabilization.get("max_zoom", 0.08),
            overlay_masks=stabilization.get("overlay_masks", ()),
        )
        view_status = "OK"
    if abs(fps - th["fps"]) / th["fps"] > 0.05:
        print(f"[WARN] video fps {fps:.2f} differs from calibration fps {th['fps']:.2f}; "
              "fan thresholds may not transfer.")
    n_fans = len(rois)
    usable = [fthr[i].get("usable", True) for i in range(n_fans)]
    analyzer = fm.MotionAnalyzer(rois, ref, fps, fan_cfg)
    machines = [fm.FanState(fthr[i]["t_on"], fthr[i]["t_off"], fan_cfg["persist"]) for i in range(n_fans)]
    fan_states = ["UNKNOWN"] * n_fans
    print(f"[INFO] camera profile={profile['name']}; stabilization="
          f"{'enabled' if tracker else 'disabled'}")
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
    analyzer_ready = True
    view_was_untrusted = False

    while f_idx < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        f_idx += 1
        t_video = a.start + f_idx / fps

        if tracker:
            frame, view_status = tracker.update(frame, t_video)
        trusted_view = view_status not in ("LOST", "VIEW_CHANGED")
        if not trusted_view:
            if not view_was_untrusted:
                analyzer_ready = False
                fan_states = ["UNKNOWN"] * n_fans
                if engine.invalidate_view() and current_alert is not None:
                    invalid_ts = (base + timedelta(seconds=t_video)).strftime("%Y-%m-%d %H:%M:%S")
                    db.close_alert(current_alert, invalid_ts, t_video, "camera_view_untrusted")
                    print(f"[ALERT] closed #{current_alert} at {invalid_ts} (camera_view_untrusted)")
                    current_alert = None
            view_was_untrusted = True
        elif view_was_untrusted:
            analyzer = fm.MotionAnalyzer(rois, ref, fps, fan_cfg)
            machines = [
                fm.FanState(fthr[i]["t_on"], fthr[i]["t_off"], fan_cfg["persist"])
                for i in range(n_fans)
            ]
            fan_states = ["UNKNOWN"] * n_fans
            analyzer_ready = True
            view_was_untrusted = False

        # fan motion (every frame, no YOLO)
        if trusted_view and analyzer_ready:
            res = analyzer.update(frame)
            if res is not None:
                for i, fr in enumerate(res["fans"]):
                    fan_states[i] = machines[i].update(fr["scores"][fthr[i]["feature"]])
            fan_room = fm.room_state(fan_states, usable)
        else:
            fan_room = "UNKNOWN"

        if f_idx % tick_frames == 0:                       # ---- one decision per tick ----
            persons, lights = [], []
            if trusted_view:
                r = model.predict(frame, conf=min_conf, imgsz=ycfg["imgsz"], verbose=False)[0]
                for b in r.boxes:
                    cls, conf = int(b.cls[0]), float(b.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].cpu().numpy().tolist()]
                    if cls == PID and conf >= ycfg["person_conf"]:
                        persons.append((x1, y1, x2, y2, conf))
                    elif cls == LID and conf >= ycfg["light_conf"]:
                        lights.append((x1, y1, x2, y2, conf))
                out = engine.step(len(persons), len(lights), fan_room)
            else:
                engine.invalidate_view()
                out = {
                    "status": "UNKNOWN",
                    "occupied": None,
                    "light_state": "UNKNOWN",
                    "fan_state": "UNKNOWN",
                    "candidate_s": 0.0,
                    "event": None,
                    "close_reason": None,
                    "reasons": [],
                }
            status = out["status"]
            if not trusted_view:
                status = "VIEW_CHANGED" if view_status == "VIEW_CHANGED" else "VIEW_UNTRUSTED"
            ts = (base + timedelta(seconds=t_video)).strftime("%Y-%m-%d %H:%M:%S")
            person_label = str(len(persons)) if trusted_view else "unknown"
            label = (f"{status} | view {view_status} | persons {person_label} | fan {out['fan_state']} | "
                     f"light {out['light_state']}")

            if out["event"] == "open":
                n_alerts += 1
                current_alert = db.open_alert(room, ts, t_video, out["reasons"])
                snap_img = annotate(frame.copy(), persons, lights, rois, fan_states, status, label, view_status)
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
                           "person_count": len(persons) if trusted_view else None,
                           "occupied": out["occupied"],
                           "light_state": out["light_state"], "fan_state": out["fan_state"],
                           "fan_detail": json.dumps({
                               "states": fan_states,
                               "profile": profile["name"],
                               "view_status": view_status,
                           }), "status": status,
                           "candidate_s": out["candidate_s"], "alert_id": current_alert})

            if out["event"] == "close":
                db.close_alert(current_alert, ts, t_video, out["close_reason"])
                print(f"[ALERT] closed #{current_alert} at {ts} ({out['close_reason']})")
                current_alert = None

            if int(t_video) % 60 == 0:
                print(f"[INFO] t={t_video:6.1f}s  {label}")

        live = annotate(frame.copy(), persons, lights, rois, fan_states, status, label, view_status)
        write_live(live, P["live_frame"])

        if a.speed > 0:
            ahead = wall0 + (t_video - a.start) / a.speed - time.time()
            if ahead > 0:
                time.sleep(ahead)

        if f_idx % clip_stride == 0:                       # pre-roll buffer for alert clips
            small = annotate(frame.copy(), persons, lights, rois, fan_states, status, label, view_status)
            ring.append(cv2.resize(small, (cw, int(h * cw / w))))

    if current_alert is not None:
        db.close_alert(current_alert, ts, t_video, "video_ended")
    cap.release()
    print(f"[DONE] {f_idx} frames, {n_alerts} alert(s). Database: {P['db']}")


if __name__ == "__main__":
    main()