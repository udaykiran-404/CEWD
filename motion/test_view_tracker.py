"""Synthetic tests for small-shift correction and fail-closed view tracking."""
import cv2
import numpy as np

from view_tracker import ViewTracker


def textured_frame():
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, (480, 640), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def shifted(frame, x, y):
    matrix = np.float32([[1, 0, x], [0, 1, y]])
    return cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]))


def test_small_shift_is_aligned_back_to_reference():
    reference = textured_frame()
    tracker = ViewTracker(reference, [], overlay_masks=[], check_every_s=0.5)
    aligned, status = tracker.update(shifted(reference, 12, 7), 0.0)
    assert status == "CORRECTED", status
    error = np.abs(aligned[30:-30, 30:-30].astype(np.int16)
                   - reference[30:-30, 30:-30].astype(np.int16)).mean()
    assert error < 12, error


def test_large_shift_is_flagged_and_not_warped():
    reference = textured_frame()
    moved = shifted(reference, 130, 0)
    tracker = ViewTracker(reference, [], overlay_masks=[], check_every_s=0.5)
    output, status = tracker.update(moved, 0.0)
    assert status == "VIEW_CHANGED", status
    assert np.array_equal(output, moved)


def test_lost_alignment_does_not_apply_previous_transform():
    reference = textured_frame()
    tracker = ViewTracker(reference, [], overlay_masks=[], check_every_s=0.5)
    _, status = tracker.update(shifted(reference, 12, 7), 0.0)
    assert status == "CORRECTED", status
    blank = np.zeros_like(reference)
    output, status = tracker.update(blank, 1.0)
    assert status == "LOST", status
    assert np.array_equal(output, blank)


if __name__ == "__main__":
    tests = [test_small_shift_is_aligned_back_to_reference,
             test_large_shift_is_flagged_and_not_warped,
             test_lost_alignment_does_not_apply_previous_transform]
    failures = 0
    for test in tests:
        try:
            test()
            print("PASS", test.__name__)
        except AssertionError as exc:
            failures += 1
            print("FAIL", test.__name__, exc)
    raise SystemExit(1 if failures else 0)
