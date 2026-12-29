"""Configuration and validation helpers for calibrated camera views."""


def resolve_camera_profile(config, requested_name=None):
    camera = config.get("camera", {})
    profiles = camera.get("profiles", {})

    if not profiles:
        fan = config.get("fan", {})
        return {
            "name": "legacy",
            "rois": fan["rois"],
            "thresholds": fan["thresholds"],
            "reference": None,
            "stabilization": {"enabled": False},
        }

    name = requested_name or camera.get("active_profile")
    if not name:
        raise ValueError("Set camera.active_profile or pass --camera-profile.")
    if name not in profiles:
        raise ValueError(
            f"Camera profile '{name}' is not configured. "
            f"Available profiles: {', '.join(sorted(profiles))}"
        )

    selected = profiles[name]
    if not isinstance(selected, dict):
        raise ValueError(f"Camera profile '{name}' must be a mapping.")
    if not selected.get("rois") or not selected.get("thresholds"):
        raise ValueError(f"Camera profile '{name}' needs 'rois' and 'thresholds' paths.")

    profile = dict(selected)
    profile["name"] = name
    profile.setdefault("reference", None)
    profile.setdefault("stabilization", {})
    return profile


def validate_profile_data(roi_data, threshold_data, frame_width, frame_height):
    expected_size = roi_data.get("frame_size")
    actual_size = [int(frame_width), int(frame_height)]
    if expected_size is None:
        raise ValueError("ROI profile must record its calibrated 'frame_size'.")
    if list(expected_size) != actual_size:
        raise ValueError(
            f"ROI profile was calibrated for {list(expected_size)}, "
            f"but the current stream is {actual_size}. Select or create a profile "
            "for this camera resolution."
        )

    fans = roi_data.get("fans")
    thresholds = threshold_data.get("fans")
    if not isinstance(fans, list) or not fans:
        raise ValueError("ROI profile must contain at least one fan.")
    if not isinstance(thresholds, dict):
        raise ValueError("Threshold profile must contain a 'fans' mapping.")
    for index in range(len(fans)):
        threshold = thresholds.get(str(index), thresholds.get(index))
        if not isinstance(threshold, dict) or not {"t_on", "t_off", "feature"} <= threshold.keys():
            raise ValueError(f"Threshold profile is missing valid thresholds for fan {index}.")
    if {str(key) for key in thresholds} != {str(index) for index in range(len(fans))}:
        raise ValueError("ROI and threshold profiles must contain exactly the same fan indexes.")

    if "cfg" not in threshold_data or "fps" not in threshold_data:
        raise ValueError("Threshold profile must include its analyzer config and calibration FPS.")
    return len(fans)
