"""Align small camera shifts to a calibrated reference view.

Large view changes and unreliable feature matches are reported, not corrected.
"""
import argparse
import math
import os

import cv2
import numpy as np


class ViewTracker:
    def __init__(
        self,
        reference_bgr,
        fan_boxes,
        check_every_s=1.0,
        max_shift_px=80,
        max_rot_deg=5.0,
        max_zoom=0.08,
        min_inliers=25,
        work_width=960,
        overlay_masks=(),
    ):
        if reference_bgr is None or reference_bgr.ndim != 3:
            raise ValueError("Reference view must be a readable color image.")
        if check_every_s <= 0 or work_width <= 0 or min_inliers < 1:
            raise ValueError("View-tracker intervals, dimensions, and inlier limits must be positive.")

        self.height, self.width = reference_bgr.shape[:2]
        self.scale = min(1.0, work_width / self.width)
        self.check_every_s = float(check_every_s)
        self.max_shift_px = float(max_shift_px)
        self.max_rot_deg = float(max_rot_deg)
        self.max_zoom = float(max_zoom)
        self.min_inliers = int(min_inliers)
        self.mask = self._make_mask(fan_boxes, overlay_masks)
        self.orb = cv2.ORB_create(nfeatures=2000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference_keypoints, self.reference_descriptors = self._features(reference_bgr)
        if (self.reference_descriptors is None
                or len(self.reference_keypoints) < self.min_inliers * 2):
            raise ValueError("Reference view has too few static features for reliable tracking.")

        self.transform = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        self.status = "OK"
        self.last_check = -float("inf")
        self.inliers = 0

    def _make_mask(self, fan_boxes, overlay_masks):
        mask_height = max(1, int(round(self.height * self.scale)))
        mask_width = max(1, int(round(self.width * self.scale)))
        mask = np.full((mask_height, mask_width), 255, dtype=np.uint8)
        for x1, y1, x2, y2 in fan_boxes:
            pad = 10
            left = max(0, int((x1 - pad) * self.scale))
            top = max(0, int((y1 - pad) * self.scale))
            right = min(mask_width, int((x2 + pad) * self.scale))
            bottom = min(mask_height, int((y2 + pad) * self.scale))
            mask[top:bottom, left:right] = 0
        for x1, y1, x2, y2 in overlay_masks:
            left = max(0, min(mask_width, int(x1 * mask_width)))
            top = max(0, min(mask_height, int(y1 * mask_height)))
            right = max(0, min(mask_width, int(x2 * mask_width)))
            bottom = max(0, min(mask_height, int(y2 * mask_height)))
            mask[top:bottom, left:right] = 0
        return mask

    def _features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.scale != 1.0:
            gray = cv2.resize(
                gray, None, fx=self.scale, fy=self.scale,
                interpolation=cv2.INTER_AREA,
            )
        return self.orb.detectAndCompute(gray, self.mask)

    def _estimate(self, frame):
        keypoints, descriptors = self._features(frame)
        if descriptors is None or len(keypoints) < self.min_inliers:
            return None, 0

        pairs = self.matcher.knnMatch(descriptors, self.reference_descriptors, k=2)
        matches = [
            first for pair in pairs if len(pair) == 2
            for first, second in [pair]
            if first.distance < 0.75 * second.distance
        ]
        if len(matches) < self.min_inliers:
            return None, len(matches)

        current = np.float32([keypoints[match.queryIdx].pt for match in matches])
        reference = np.float32([
            self.reference_keypoints[match.trainIdx].pt for match in matches
        ])
        transform, inlier_mask = cv2.estimateAffinePartial2D(
            current, reference, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        if transform is None or inliers < self.min_inliers:
            return None, inliers

        transform = transform.astype(np.float32)
        transform[:, 2] /= self.scale
        return transform, inliers

    def _movement(self, transform):
        a = float(transform[0, 0])
        b = float(transform[1, 0])
        center_x, center_y = self.width / 2.0, self.height / 2.0
        mapped_x = a * center_x - b * center_y + float(transform[0, 2])
        mapped_y = b * center_x + a * center_y + float(transform[1, 2])
        shift = math.hypot(mapped_x - center_x, mapped_y - center_y)
        rotation = math.degrees(math.atan2(b, a))
        zoom = math.hypot(a, b) - 1.0
        return shift, rotation, zoom

    def update(self, frame, time_s):
        if frame is None or frame.shape[:2] != (self.height, self.width):
            self.status = "VIEW_CHANGED"
            return frame, self.status

        if time_s - self.last_check >= self.check_every_s:
            self.last_check = time_s
            transform, self.inliers = self._estimate(frame)
            if transform is None:
                self.status = "LOST"
            else:
                shift, rotation, zoom = self._movement(transform)
                if (shift > self.max_shift_px or abs(rotation) > self.max_rot_deg
                        or abs(zoom) > self.max_zoom):
                    self.status = "VIEW_CHANGED"
                else:
                    self.transform = transform
                    identity = shift < 0.7 and abs(rotation) < 0.1 and abs(zoom) < 0.002
                    self.status = "OK" if identity else "CORRECTED"

        if self.status in ("LOST", "VIEW_CHANGED"):
            return frame, self.status
        if self.status == "OK":
            return frame, self.status

        aligned = cv2.warpAffine(
            frame, self.transform, (self.width, self.height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, self.status


def main():
    parser = argparse.ArgumentParser(description="Extract a reference frame for a camera profile.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--out", required=True, help="Reference image path for this camera profile")
    args = parser.parse_args()
    if args.time < 0:
        parser.error("--time must be non-negative")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read a frame at {args.time:.2f} seconds.")

    output = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    if not cv2.imwrite(output, frame):
        raise SystemExit(f"Could not write reference image: {output}")
    print(f"Saved reference view: {output}")
    print("Use a frame from this camera position; keep this image local if it contains people or sensitive scene details.")


if __name__ == "__main__":
    main()
