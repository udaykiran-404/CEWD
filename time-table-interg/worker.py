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
import logging
import os
import sys
import time
from collections import deque
from datetime import datetime, timedelta

import cv2
import numpy as np
import yaml
from dotenv import load_dotenv

# The Claude worker reuses the production motion modules and also keeps
# timetable/notification modules beside this script.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOTION_DIR = os.path.join(PROJECT_ROOT, "motion")
if MOTION_DIR not in sys.path:
    sys.path.append(MOTION_DIR)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

import fan_motion as fm
from decision import DecisionEngine
from notifications import AlertNotifier, NotificationError
from store import Store
from timetable.runtime import TimetableRuntime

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
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--start", type=float, default=0.0, help="start time in the video (s)")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds to process (0 = to end)")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="replay speed (1 = real time, 4 = 4x). 0 = as fast as possible")
    ap.add_argument("--reset-db", action="store_true", help="clear old records and alerts first")
    a = ap.parse_args()

    with open(a.config, encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)
    cfg["policy"] = dict(cfg.get("policy") or {})
    cfg["policy"]["fallback_recipient"] = os.path.expandvars(
        str(cfg["policy"].get("fallback_recipient") or "")
    )

    # The checked-in timetable config uses motion/ as its runtime asset root.
    # Resolve those relative paths here so worker.py works from time-table-interg/ or motion/.
    config_root = os.path.abspath(MOTION_DIR)
    def asset_path(path):
        return path if os.path.isabs(path) else os.path.join(config_root, path)

    dcfg, ycfg, room = cfg["decision"], cfg["yolo"], cfg["room"]
    timetable_cfg = cfg.get("timetable") or {}
    room_id = int(timetable_cfg.get("room_id", 1))
    tick = dcfg["tick_s"]
    P = cfg["paths"]
    P = {key: asset_path(value) for key, value in P.items()}
    ycfg = dict(ycfg)
    ycfg["model"] = asset_path(ycfg["model"])
    cfg["fan"] = dict(cfg["fan"])
    cfg["fan"]["rois"] = asset_path(cfg["fan"]["rois"])
    cfg["fan"]["thresholds"] = asset_path(cfg["fan"]["thresholds"])
    cfg["view"] = dict(cfg.get("view") or {})
    if cfg["view"].get("reference"):
        cfg["view"]["reference"] = asset_path(cfg["view"]["reference"])
    for d in (os.path.dirname(P["live_frame"]), P["snapshots"], P["clips"]):
        os.makedirs(d, exist_ok=True)

    # ---- model ---------------------------------------------------------------------------
    from ultralytics import YOLO                   # imported here so tests can mock it
    model = YOLO(ycfg["model"])
    ids = {n.casefold(): i for i, n in model.names.items()}
    if "person" not in ids or "light_on" not in ids:
        raise SystemExit(f"Model classes {model.names} must contain 'person' and 'light_on'.")
    PID, LID = ids["person"], ids["light_on"]
    FID = ids.get("fan")
    min_conf = min(ycfg["person_conf"], ycfg["light_conf"])

    # ---- video, fan strips, frozen fan thresholds -----------------------------------------
    cap, fps = fm.open_video(a.video, a.start)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    th = json.load(open(cfg["fan"]["thresholds"]))
    fan_cfg = th["cfg"]
    fthr = {int(k): v for k, v in th["fans"].items()}
    rois, ref, droi = fm.load_rois(cfg["fan"]["rois"], w, h, fan_cfg.get("roi_mode", "strip"))
    fan_boxes = [tuple(f["box"]) for f in droi["fans"]]

    # optional: keep the fixed ROIs valid if the camera is nudged
    vt, view_status, bad_since = None, "OK", None
    vcfg = cfg.get("view") or {}
    if vcfg.get("reference") and os.path.exists(vcfg["reference"]):
        from view_tracker import ViewTracker
        ref_img = cv2.imread(vcfg["reference"])
        if ref_img.shape[1] != w or ref_img.shape[0] != h:
            raise SystemExit("view.reference image size differs from the video size.")
        vt = ViewTracker(ref_img, fan_boxes, check_every_s=vcfg.get("check_every_s", 5.0),
                         max_shift_px=vcfg.get("max_shift_px", 200), min_inliers=vcfg.get("min_inliers", 25))
        print("[INFO] view stabiliser ON")
    else:
        print("[INFO] view stabiliser OFF (no reference image): ROIs assume the camera has not moved.")
    if abs(fps - th["fps"]) / th["fps"] > 0.05:
        print(f"[WARN] video fps {fps:.2f} differs from calibration fps {th['fps']:.2f}; "
              "fan thresholds may not transfer.")
    n_fans = len(rois)
    usable = [fthr[i].get("usable", True) for i in range(n_fans)]

    # ---- start-up check: find the fans again and compare with the saved ROIs ---------------
    setup_outcome, provisional = "SKIPPED", False
    acfg = cfg.get("auto_setup") or {}
    if acfg.get("enabled"):
        import autosetup as au
        if FID is None:
            raise SystemExit("auto_setup needs a 'fan' class in the model.")
        tracker0 = None
        if vt is not None:
            tracker0 = ViewTracker(ref_img, fan_boxes, check_every_s=vcfg.get("check_every_s", 5.0),
                                   max_shift_px=vcfg.get("max_shift_px", 200), min_inliers=vcfg.get("min_inliers", 25))
        frames0 = au.collect_frames(a.video, a.start, acfg.get("setup_s", 15), acfg.get("every_s", 1.5), tracker0)
        fresh = au.detect_fresh(model, FID, frames0, acfg.get("conf", 0.35), ycfg["imgsz"], acfg.get("min_frac", 0.4))
        rec_ = au.reconcile(fan_boxes, [f["box"] for f in fresh], acfg.get("iou_ok", 0.4))
        setup_outcome = rec_["outcome"]
        print(f"[SETUP] {len(frames0)} start-up frames, {len(fresh)} fan(s) found, saved={n_fans} -> {setup_outcome}"
              f" (IoU per fan: {rec_['ious']})")
        if setup_outcome == "PARTIAL":
            for i, j in rec_["pairs"].items():
                if j is None:
                    usable[i] = False
                    print(f"[SETUP] saved fan {i} not found again: disabled for this session")
        elif setup_outcome == "ADJUSTED":
            saved_strips = [tuple(f["strip"]) for f in droi["fans"]]
            rois, ref, (sdx, sdy) = au.adjust(fan_boxes, saved_strips, tuple(droi["reference"]),
                                              [f["box"] for f in fresh], rec_["pairs"], w, h)
            provisional = not acfg.get("allow_provisional_alerts", False)
            os.makedirs(os.path.dirname(os.path.abspath(cfg["fan"]["rois"])), exist_ok=True)
            prop = os.path.join(os.path.dirname(os.path.abspath(cfg["fan"]["rois"])), "rois_auto.json")
            json.dump({"frame_size": [w, h], "reference": list(ref), "note": "PROVISIONAL, from start-up check",
                       "fans": [{"id": i, "box": list(fresh[rec_["pairs"][i]]["box"]), "strip": list(rois[i])}
                                for i in range(n_fans)]}, open(prop, "w"), indent=2)
            print(f"[SETUP] ROIs re-derived (view moved by about {sdx:.0f},{sdy:.0f} px). PROVISIONAL: "
                  f"{'fan alerts OFF until confirmed' if provisional else 'fan alerts ON (allow_provisional_alerts)'}. "
                  f"Proposal saved to {prop}")
        elif setup_outcome == "FAILED":
            provisional = True
            print("[SETUP] could not find the fans again: fan state stays UNKNOWN this session.")
        cap.release()
        cap, fps = fm.open_video(a.video, a.start)             # rewind for the main run

    analyzer = fm.MotionAnalyzer(rois, ref, fps, fan_cfg)
    machines = [fm.FanState(fthr[i]["t_on"], fthr[i]["t_off"], fan_cfg["persist"]) for i in range(n_fans)]
    fan_states = ["UNKNOWN"] * n_fans
    print(f"[INFO] {n_fans} fan strips, usable={usable}")

    # ---- storage / engine ----------------------------------------------------------------
    db = Store(P["db"], tick_s=tick)
    if a.reset_db:
        db.reset()
    engine = DecisionEngine(dcfg, tick, policy_cfg=cfg.get("policy"))
    notifier = AlertNotifier(cfg.get("notifications"))
    timetable_runtime = TimetableRuntime(timetable_cfg)
    base = datetime.fromisoformat(cfg["video_start_datetime"])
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

        if vt is not None:                                   # align the frame to the calibration view
            frame, new_status = vt.update(frame, t_video)
            if new_status != view_status:
                print(f"[VIEW] {view_status} -> {new_status} at {t_video:.0f}s (inliers {vt.inliers})")
                view_status = new_status
            bad_since = (bad_since if bad_since is not None else t_video) if view_status in ("VIEW_CHANGED", "LOST") else None

        # fan motion (every frame, no YOLO)
        res = analyzer.update(frame)
        if res is not None:
            for i, fr in enumerate(res["fans"]):
                fan_states[i] = machines[i].update(fr["scores"][fthr[i]["feature"]])
        fan_room = fm.room_state(fan_states, usable)
        if vt is not None and bad_since is not None and (
                view_status == "VIEW_CHANGED" or t_video - bad_since > vcfg.get("lost_grace_s", 60)):
            fan_room = "UNKNOWN"                              # ROIs cannot be trusted: never alert on fan state
        if provisional:
            fan_room = "UNKNOWN"                              # start-up ROIs not confirmed: no fan-based alerts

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
            decision_now = base + timedelta(seconds=t_video)
            schedule_ctx = timetable_runtime.get_context(decision_now)
            out = engine.step(
                len(persons), len(lights), fan_room,
                schedule_ctx=schedule_ctx, now=decision_now,
            )
            status = out["status"]
            ts = (base + timedelta(seconds=t_video)).strftime("%Y-%m-%d %H:%M:%S")
            label = (f"{status} | persons {len(persons)} | fan {out['fan_state']} | "
                     f"light {out['light_state']}" + ("" if view_status in ("OK", "CORRECTED") else f" | view {view_status}"))

            if out["event"] == "open":
                n_alerts += 1
                current_alert = db.open_alert(
                    room, ts, t_video, out["reasons"], room_id=room_id,
                    responsible_session=out["responsible_session"], recipient=out["recipient"],
                )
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
                try:
                    recipients = timetable_runtime.get_authority_recipients()
                    delivery_recipient = (
                        ", ".join(dict.fromkeys(recipients))
                        or out.get("recipient")
                        or None
                    )
                    sent, reason = notifier.send_alert(
                        current_alert, room, ts, delivery_recipient, out["reasons"],
                        out["responsible_session"],
                    )
                    status_name = "SENT" if sent else "SKIPPED"
                    db.record_notification(
                        current_alert, delivery_recipient, ts, status_name, reason,
                    )
                    if sent:
                        print(f"[NOTIFY] sent alert #{current_alert} to {delivery_recipient}")
                    else:
                        print(f"[NOTIFY] alert #{current_alert} skipped ({reason})")
                except NotificationError as exc:
                    db.record_notification(current_alert, out["recipient"], ts, "FAILED", str(exc))
                    print(f"[WARN] {exc}")

            db.add_record({"ts": ts, "video_t": round(t_video, 2), "room": room,
                           "person_count": len(persons), "occupied": out["occupied"],
                           "light_state": out["light_state"], "fan_state": out["fan_state"],
                           "fan_detail": json.dumps({"fans": fan_states, "view": view_status, "setup": setup_outcome}), "status": status,
                           "candidate_s": out["candidate_s"], "alert_id": current_alert})

            if out["event"] == "close":
                db.close_alert(current_alert, ts, t_video, out["close_reason"])
                print(f"[ALERT] closed #{current_alert} at {ts} ({out['close_reason']})")
                current_alert = None

            if int(t_video) % 60 == 0:
                print(f"[INFO] t={t_video:6.1f}s  {label}")

        live = annotate(frame.copy(), persons, lights, rois, fan_states, status, label)
        write_live(live, P["live_frame"])

        if a.speed > 0:
            ahead = wall0 + (t_video - a.start) / a.speed - time.time()
            if ahead > 0:
                time.sleep(ahead)

        if f_idx % clip_stride == 0:                       # pre-roll buffer for alert clips
            small = annotate(frame.copy(), persons, lights, rois, fan_states, status, label)
            ring.append(cv2.resize(small, (cw, int(h * cw / w))))

    if current_alert is not None:
        db.close_alert(current_alert, ts, t_video, "video_ended", status="AUTO_CLOSED")
    cap.release()
    db.close()
    print(f"[DONE] {f_idx} frames, {n_alerts} alert(s). Database: {P['db']}")


if __name__ == "__main__":
    main()
