"""Alert persistence and old-schema migration tests."""
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from store import Store


def test_new_alert_persists_snapshot_recipient_room_and_status():
    with tempfile.TemporaryDirectory() as folder:
        store = Store(str(Path(folder) / "cewd.db"), tick_s=1)
        snapshot = {
            "subject": "Physics", "faculty_name": "Dr Grace",
            "faculty_email": "grace@example.test",
        }
        alert_id = store.open_alert(
            "C-18", "2026-09-03 14:30:00", 30.0, ["fan"],
            room_id=7, responsible_session=snapshot, recipient="grace@example.test",
        )
        row = store.open_alert_row("C-18")
        assert row["id"] == alert_id and row["room_id"] == 7
        assert json.loads(row["responsible_session"]) == snapshot
        assert row["recipient"] == "grace@example.test" and row["status"] == "PENDING"
        store.set_alert_status(alert_id, "ACKNOWLEDGED")
        assert store.open_alert_row("C-18")["status"] == "ACKNOWLEDGED"
        store.close_alert(alert_id, "2026-09-03 14:40:00", 630.0, "person_arrived")
        closed = store.recent_alerts()[0]
        assert closed["status"] == "RESOLVED" and closed["close_reason"] == "person_arrived"
        store.close()


def test_existing_alert_schema_migrates_without_losing_rows():
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "legacy.db")
        connection = sqlite3.connect(path)
        connection.executescript("""
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE records(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, video_t REAL, room TEXT NOT NULL,
                person_count INTEGER, occupied INTEGER, light_state TEXT, fan_state TEXT, fan_detail TEXT,
                status TEXT, candidate_s REAL, alert_id INTEGER
            );
            CREATE TABLE alerts(
                id INTEGER PRIMARY KEY AUTOINCREMENT, room TEXT NOT NULL, start_ts TEXT NOT NULL,
                end_ts TEXT, start_video_t REAL, end_video_t REAL, reasons TEXT,
                snapshot_path TEXT, clip_path TEXT, close_reason TEXT
            );
            INSERT INTO alerts(room,start_ts,end_ts,reasons) VALUES(
                'C-18','2026-09-03 14:00:00','2026-09-03 14:05:00','fan'
            );
        """)
        connection.commit()
        connection.close()

        store = Store(path)
        alert = store.recent_alerts()[0]
        assert alert["room_id"] == 1 and alert["status"] == "RESOLVED"
        assert alert["responsible_session"] is None and alert["recipient"] is None
        store.close()


def test_status_values_are_checked_and_video_end_can_auto_close():
    with tempfile.TemporaryDirectory() as folder:
        store = Store(str(Path(folder) / "cewd.db"))
        alert_id = store.open_alert("C-18", "2026-09-03 14:00:00", 0.0, ["light"])
        store.close_alert(alert_id, "2026-09-03 14:05:00", 300.0, "video_ended", "AUTO_CLOSED")
        assert store.recent_alerts()[0]["status"] == "AUTO_CLOSED"
        try:
            store.set_alert_status(alert_id, "UNKNOWN")
        except ValueError:
            store.close()
            return
        store.close()
        raise AssertionError("invalid alert status was accepted")


def test_notification_delivery_is_persisted_per_alert():
    with tempfile.TemporaryDirectory() as folder:
        store = Store(str(Path(folder) / "cewd.db"))
        alert_id = store.open_alert(
            "C-18", "2026-09-03T14:00:00", 10, ["fan"],
            recipient="faculty@example.test",
        )
        notification_id = store.record_notification(
            alert_id, "faculty@example.test", "2026-09-03T14:00:00",
            "SENT",
        )
        rows = store.notifications_for_alert(alert_id)
        assert notification_id == rows[0]["id"]
        assert rows[0]["status"] == "SENT"
        store.close()


if __name__ == "__main__":
    failures = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("PASS", name)
            except AssertionError as error:
                failures += 1
                print("FAIL", name, error)
    raise SystemExit(bool(failures))
