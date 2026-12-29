"""Tests for explicit camera-profile selection and validation."""
import sys

from camera_profiles import resolve_camera_profile, validate_profile_data


def test_active_profile_is_selected_by_default():
    config = {
        "camera": {
            "active_profile": "north",
            "profiles": {
                "north": {"rois": "north.json", "thresholds": "north-th.json"},
                "south": {"rois": "south.json", "thresholds": "south-th.json"},
            },
        }
    }
    selected = resolve_camera_profile(config)
    assert selected["name"] == "north"
    assert selected["rois"] == "north.json"


def test_cli_profile_overrides_configured_active_profile():
    config = {
        "camera": {
            "active_profile": "north",
            "profiles": {
                "north": {"rois": "north.json", "thresholds": "north-th.json"},
                "south": {"rois": "south.json", "thresholds": "south-th.json"},
            },
        }
    }
    assert resolve_camera_profile(config, "south")["name"] == "south"


def test_unknown_profile_is_rejected():
    try:
        resolve_camera_profile({"camera": {"profiles": {"north": {}}}}, "south")
    except ValueError as exc:
        assert "Available profiles: north" in str(exc)
    else:
        raise AssertionError("An unconfigured camera profile must be rejected.")


def test_legacy_fan_config_remains_supported():
    selected = resolve_camera_profile({
        "fan": {"rois": "rois.json", "thresholds": "thresholds.json"}
    })
    assert selected["name"] == "legacy"
    assert selected["stabilization"]["enabled"] is False


def test_profile_requires_matching_resolution_and_threshold_per_fan():
    rois = {"frame_size": [640, 480], "fans": [{}, {}]}
    thresholds = {
        "fps": 25,
        "cfg": {},
        "fans": {
            "0": {"t_on": 0.5, "t_off": 0.2, "feature": "diff"},
            "1": {"t_on": 0.6, "t_off": 0.3, "feature": "diff"},
        },
    }
    assert validate_profile_data(rois, thresholds, 640, 480) == 2
    try:
        validate_profile_data(rois, thresholds, 1280, 720)
    except ValueError as exc:
        assert "Select or create a profile" in str(exc)
    else:
        raise AssertionError("A mismatched frame size must be rejected.")


def test_missing_fan_threshold_is_rejected():
    rois = {"frame_size": [640, 480], "fans": [{}, {}]}
    thresholds = {"fps": 25, "cfg": {}, "fans": {"0": {"t_on": 0, "t_off": 0, "feature": "diff"}}}
    try:
        validate_profile_data(rois, thresholds, 640, 480)
    except ValueError as exc:
        assert "fan 1" in str(exc)
    else:
        raise AssertionError("Every ROI needs a matching calibrated threshold.")


if __name__ == "__main__":
    failures = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("PASS", name)
            except AssertionError as exc:
                failures += 1
                print("FAIL", name, exc)
    sys.exit(1 if failures else 0)
