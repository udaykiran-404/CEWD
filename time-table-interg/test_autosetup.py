"""Unit tests for autosetup.reconcile / map_strip. Run from the cewd folder:  py tests/test_autosetup.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "motion"))
import autosetup as au

SAVED = [(168, 221, 361, 293), (300, 57, 1130, 329), (689, 210, 844, 285), (1111, 262, 1392, 324)]


def jitter(boxes, dx=0, dy=0):
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy) for x1, y1, x2, y2 in boxes]


def test_same_view_confirmed():
    assert au.reconcile(SAVED, jitter(SAVED, 4, -3))["outcome"] == "CONFIRMED"

def test_extra_fresh_fan_is_ignored():
    r = au.reconcile(SAVED, jitter(SAVED) + [(1500, 100, 1700, 160)])
    assert r["outcome"] == "CONFIRMED" and all(v is not None for v in r["pairs"].values())

def test_missing_fan_is_partial():
    r = au.reconcile(SAVED, jitter(SAVED)[:3])
    assert r["outcome"] == "PARTIAL" and r["pairs"][3] is None and r["pairs"][0] == 0

def test_moved_view_same_count_is_adjusted_and_paired_left_to_right():
    r = au.reconcile(SAVED, jitter(SAVED, 300, 120))
    assert r["outcome"] == "ADJUSTED" and r["pairs"] == {0: 0, 1: 1, 2: 2, 3: 3}

def test_moved_view_different_count_fails():
    assert au.reconcile(SAVED, jitter(SAVED, 300, 120)[:2])["outcome"] == "FAILED"

def test_nothing_found_fails():
    assert au.reconcile(SAVED, [])["outcome"] == "FAILED"

def test_two_saved_fans_cannot_claim_same_fresh_box():
    r = au.reconcile([(0, 0, 100, 50), (10, 0, 110, 50)], [(5, 0, 105, 50)])
    assert sum(v is not None for v in r["pairs"].values()) == 1

def test_strip_keeps_relative_position():
    s = au.map_strip((100, 100, 300, 200), (100, 150, 300, 170), (500, 300, 700, 400))
    assert tuple(round(v) for v in s) == (500, 350, 700, 370)
    s2 = au.map_strip((100, 100, 300, 200), (100, 150, 300, 170), (500, 300, 900, 500))   # bigger box: scaled
    assert tuple(round(v) for v in s2) == (500, 400, 900, 440)

def test_adjust_moves_reference_by_median_drift():
    strips = [(168, 255, 300, 290), (300, 258, 1200, 305), (695, 240, 845, 278), (1215, 288, 1390, 324)]
    fresh = jitter(SAVED, 100, 40)                     # whole view moved by (+100, +40)
    pairs = {i: i for i in range(4)}
    rois, ref, (dx, dy) = au.adjust(SAVED, strips, (1520, 579, 1750, 687), fresh, pairs, 1920, 1080)
    assert (round(dx), round(dy)) == (100, 40)
    assert ref == (1620, 619, 1850, 727), ref
    assert rois[0] == (268, 295, 400, 330), rois[0]    # strip moved with its fan, same size


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    sys.exit(1 if fails else 0)
