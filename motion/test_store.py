"""Persistence test for records captured while a camera view is untrusted."""
import os
import tempfile

import pandas as pd

from store import Store


def test_unknown_measurements_remain_null_and_do_not_count_as_off():
    with tempfile.TemporaryDirectory() as temp_dir:
        db = Store(os.path.join(temp_dir, "test.db"), tick_s=1)
        db.add_record({
            "ts": "2026-09-03 14:00:00",
            "video_t": 0.0,
            "room": "test",
            "person_count": None,
            "occupied": None,
            "light_state": "UNKNOWN",
            "fan_state": "UNKNOWN",
            "fan_detail": "{}",
            "status": "VIEW_UNTRUSTED",
            "candidate_s": 0.0,
            "alert_id": None,
        })
        record = db.latest_record("test")
        report = db.report("hour").iloc[0]
        assert record["person_count"] is None
        assert record["occupied"] is None
        assert record["fan_state"] == "UNKNOWN"
        assert pd.isna(report["occupied_min"])
        assert pd.isna(report["appliance_on_min"])
        db.con.close()


if __name__ == "__main__":
    test_unknown_measurements_remain_null_and_do_not_count_as_off()
    print("PASS test_unknown_measurements_remain_null_and_do_not_count_as_off")
