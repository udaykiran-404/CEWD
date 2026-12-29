"""
View stabiliser: keeps the fixed fan ROIs valid when the camera is nudged.

It compares the live view with a REFERENCE frame (taken in the view where rois.json was made),
using ORB features on the static scene (fans, the on-screen date/time and the camera label are
masked out). Every few seconds it estimates a similarity transform (shift, small rotation, small
zoom) and, if the view has moved, warps each incoming frame back onto the reference view. The
fixed ROIs, thresholds and reference patch then still line up.

It does NOT make a different viewpoint work. If the view moved too much, or too few static
features match, it reports VIEW_CHANGED or LOST so the system can ask for recalibration.

Status values: OK (no correction needed), CORRECTED (shift applied), VIEW_CHANGED, LOST
"""
import math

import cv2
import numpy as np

# regions burned into the picture by the camera (they do NOT move when the camera moves):
# (x1, y1, x2, y2) as fractions of the frame. Adjust if your overlay is elsewhere.
DEFAULT_OVERLAY_MASKS = [(0.74, 0.02, 0.99, 0.12),   # date / time, top right
                         (0.00, 0.89, 0.13, 0.99)]   # camera label, bottom left


class ViewTracker:
    def __init__(self, reference_bgr, fan_boxes, check_every_s=5.0, max_shift_px=200,
                 max_rot_deg=10.0, max_zoom=0.15, min_inliers=25, work_width=960,
                 overlay_masks=DEFAULT_OVERLAY_MASKS):
        self.h, self.w = reference_bgr.shape[:2]
        self.s = min(1.0, work_width / self.w)
        self.cfg = dict(check_every_s=check_every_s, max_shift_px=max_shift_px,
                        max_rot_deg=max_rot_deg, max_zoom=max_zoom, min_inliers=min_inliers)
        self.mask = self._make_mask(fan_boxes, overlay_masks)
        self.orb = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kp_ref, self.des_ref = self._features(reference_bgr)
        if self.des_ref is None or len(self.kp_ref) < 50:
            raise ValueError("Reference frame has too few features for view tracking.")
        self.M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)     # maps CURRENT view -> REFERENCE view
        self.status, self.last_check, self.inliers = "OK", -1e9, 0

    # ---- internals -------------------------------------------------------------------------
    def _make_mask(self, fan_boxes, overlay):
        m = np.full((int(self.h * self.s), int(self.w * self.s)), 255, np.uint8)
        for x1, y1, x2, y2 in fan_boxes:
            pad = 10
            m[int(max(0, y1 - pad) * self.s):int((y2 + pad) * self.s),
              int(max(0, x1 - pad) * self.s):int((x2 + pad) * self.s)] = 0
        for fx1, fy1, fx2, fy2 in overlay:
            m[int(fy1 * m.shape[0]):int(fy2 * m.shape[0]), int(fx1 * m.shape[1]):int(fx2 * m.shape[1])] = 0
        return m

    def _features(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.s != 1:
            g = cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        return self.orb.detectAndCompute(g, self.mask)

    def _estimate(self, bgr):
        kp, des = self._features(bgr)
        if des is None or len(kp) < 30:
            return None, 0
        good = [a for a, b in (m for m in self.matcher.knnMatch(des, self.des_ref, k=2) if len(m) == 2)
                if a.distance < 0.75 * b.distance]
        if len(good) < self.cfg["min_inliers"]:
            return None, len(good)
        cur = np.float32([kp[m.queryIdx].pt for m in good])
        ref = np.float32([self.kp_ref[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(cur, ref, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        n_in = int(inl.sum()) if inl is not None else 0
        if M is None or n_in < self.cfg["min_inliers"]:
            return None, n_in
        M = M.astype(np.float32)
        M[:, 2] /= self.s                                 # translation back to full resolution
        return M, n_in

    @staticmethod
    def _describe(M):
        a, b = float(M[0, 0]), float(M[1, 0])
        return math.hypot(float(M[0, 2]), float(M[1, 2])), math.degrees(math.atan2(b, a)), math.hypot(a, b) - 1.0

    # ---- public ----------------------------------------------------------------------------
    def update(self, frame, t):
        """Returns (frame aligned to the reference view, status)."""
        if t - self.last_check >= self.cfg["check_every_s"]:
            self.last_check = t
            M, self.inliers = self._estimate(frame)
            if M is None:
                self.status = "LOST"
            else:
                shift, rot, zoom = self._describe(M)
                c = self.cfg
                if shift > c["max_shift_px"] or abs(rot) > c["max_rot_deg"] or abs(zoom) > c["max_zoom"]:
                    self.status = "VIEW_CHANGED"
                else:
                    self.M = M
                    self.status = "OK" if (shift < 0.7 and abs(rot) < 0.1 and abs(zoom) < 0.002) else "CORRECTED"
        if self.status in ("OK", "LOST", "VIEW_CHANGED") and self.status != "CORRECTED":
            shift, rot, zoom = self._describe(self.M)
            identity = shift < 0.7 and abs(rot) < 0.1 and abs(zoom) < 0.002
        else:
            identity = False
        if identity or self.status == "VIEW_CHANGED":
            return frame, self.status
        out = cv2.warpAffine(frame, self.M, (self.w, self.h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        return out, self.status


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Save a reference frame (the view rois.json was made in).")
    ap.add_argument("--video", required=True)
    ap.add_argument("--time", type=float, default=5.0, help="second of the video to use")
    ap.add_argument("--out", default="data/reference_view.jpg")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.time * 1000)
    ok, fr = cap.read()
    if not ok:
        raise SystemExit("Could not read a frame at that time.")
    import os
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, fr)
    print("Saved", a.out, "- use a frame from the SAME view as rois.json and with the room as static as possible.")
