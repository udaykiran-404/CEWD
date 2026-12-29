"""SQLite storage for the worker and the existing dashboard reader."""

import json
import os
import sqlite3
from typing import Any

import pandas as pd

ALERT_STATUSES = {"PENDING", "ACKNOWLEDGED", "RESOLVED", "AUTO_CLOSED"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS records(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, video_t REAL, room TEXT NOT NULL,
  person_count INTEGER, occupied INTEGER, light_state TEXT, fan_state TEXT, fan_detail TEXT,
  status TEXT, candidate_s REAL, alert_id INTEGER);
CREATE INDEX IF NOT EXISTS idx_records_ts ON records(ts);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, room TEXT NOT NULL, start_ts TEXT NOT NULL, end_ts TEXT,
  start_video_t REAL, end_video_t REAL, reasons TEXT, snapshot_path TEXT, clip_path TEXT,
  close_reason TEXT, room_id INTEGER NOT NULL DEFAULT 1,
  responsible_session TEXT, recipient TEXT,
  status TEXT NOT NULL DEFAULT 'PENDING'
    CHECK(status IN ('PENDING','ACKNOWLEDGED','RESOLVED','AUTO_CLOSED')));
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id INTEGER NOT NULL,
  recipient TEXT, sent_at TEXT NOT NULL, status TEXT NOT NULL,
  error TEXT,
  FOREIGN KEY(alert_id) REFERENCES alerts(id));
CREATE INDEX IF NOT EXISTS idx_notifications_alert_id ON notifications(alert_id);
"""


class Store:
    def __init__(self, path: str, tick_s: float | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.con = sqlite3.connect(path, timeout=15, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        self._migrate_alerts()
        self.con.execute("CREATE INDEX IF NOT EXISTS idx_alerts_room_id ON alerts(room_id)")
        if tick_s is not None:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES('tick_s', ?)", (str(tick_s),))
        self.con.commit()

    def close(self) -> None:
        self.con.close()

    def _migrate_alerts(self) -> None:
        """Add M3 alert columns to existing databases without discarding history."""
        columns = {row["name"] for row in self.con.execute("PRAGMA table_info(alerts)")}
        migrations = {
            "room_id": "INTEGER NOT NULL DEFAULT 1",
            "responsible_session": "TEXT",
            "recipient": "TEXT",
            "status": "TEXT NOT NULL DEFAULT 'PENDING'",
        }
        for name, declaration in migrations.items():
            if name not in columns:
                self.con.execute(f"ALTER TABLE alerts ADD COLUMN {name} {declaration}")
        self.con.execute("UPDATE alerts SET status='RESOLVED' WHERE end_ts IS NOT NULL AND status='PENDING'")

    def reset(self) -> None:
        self.con.executescript("DELETE FROM records; DELETE FROM alerts;")
        self.con.commit()

    def add_record(self, record: dict[str, Any]) -> None:
        self.con.execute(
            "INSERT INTO records(ts,video_t,room,person_count,occupied,light_state,fan_state,"
            "fan_detail,status,candidate_s,alert_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (record["ts"], record["video_t"], record["room"], record["person_count"],
             int(record["occupied"]) if record["occupied"] is not None else None,
             record["light_state"], record["fan_state"], record["fan_detail"], record["status"],
             record["candidate_s"], record["alert_id"]),
        )
        self.con.commit()

    def open_alert(
        self, room: str, ts: str, video_t: float, reasons: list[str], *,
        room_id: int = 1, responsible_session: dict[str, Any] | None = None,
        recipient: str | None = None,
    ) -> int:
        session_json = (
            json.dumps(responsible_session, ensure_ascii=True)
            if responsible_session is not None else None
        )
        cur = self.con.execute(
            "INSERT INTO alerts(room,start_ts,start_video_t,reasons,room_id,responsible_session,"
            "recipient,status) VALUES(?,?,?,?,?,?,?,'PENDING')",
            (room, ts, video_t, ",".join(reasons), room_id, session_json, recipient),
        )
        self.con.commit()
        return int(cur.lastrowid)

    def set_alert_media(self, alert_id: int, snapshot: str, clip: str | None) -> None:
        self.con.execute(
            "UPDATE alerts SET snapshot_path=?, clip_path=? WHERE id=?",
            (snapshot, clip, alert_id),
        )
        self.con.commit()

    def set_alert_status(self, alert_id: int, status: str) -> None:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Unsupported alert status: {status}")
        self.con.execute("UPDATE alerts SET status=? WHERE id=?", (status, alert_id))
        self.con.commit()

    def record_notification(
        self, alert_id: int, recipient: str | None, sent_at: str,
        status: str, error: str | None = None,
    ) -> int:
        if status not in {"SENT", "FAILED", "SKIPPED"}:
            raise ValueError(f"Unsupported notification status: {status}")
        cur = self.con.execute(
            "INSERT INTO notifications(alert_id,recipient,sent_at,status,error) "
            "VALUES(?,?,?,?,?)",
            (alert_id, recipient, sent_at, status, error),
        )
        self.con.commit()
        return int(cur.lastrowid)

    def notifications_for_alert(self, alert_id: int) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT * FROM notifications WHERE alert_id=? ORDER BY id DESC", (alert_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def close_alert(
        self, alert_id: int, ts: str, video_t: float, reason: str,
        status: str = "RESOLVED",
    ) -> None:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Unsupported alert status: {status}")
        self.con.execute(
            "UPDATE alerts SET end_ts=?, end_video_t=?, close_reason=?, status=? WHERE id=?",
            (ts, video_t, reason, status, alert_id),
        )
        self.con.commit()

    def tick_s(self) -> float:
        row = self.con.execute("SELECT value FROM meta WHERE key='tick_s'").fetchone()
        return float(row["value"]) if row else 1.0

    def latest_record(self, room: str | None = None) -> dict[str, Any] | None:
        query, args = "SELECT * FROM records", ()
        if room:
            query, args = query + " WHERE room=?", (room,)
        row = self.con.execute(query + " ORDER BY id DESC LIMIT 1", args).fetchone()
        return dict(row) if row else None

    def open_alert_row(self, room: str | None = None) -> dict[str, Any] | None:
        query, args = "SELECT * FROM alerts WHERE end_ts IS NULL", ()
        if room:
            query, args = query + " AND room=?", (room,)
        row = self.con.execute(query + " ORDER BY id DESC LIMIT 1", args).fetchone()
        return dict(row) if row else None

    def recent_alerts(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self.con.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def report(self, period: str = "hour"):
        """Report per-hour/day totals from the existing 1-record-per-tick data."""
        n = 13 if period == "hour" else 10
        tick = self.tick_s()
        df = pd.read_sql_query(
            f"""SELECT substr(ts,1,{n}) AS period,
                       SUM(occupied) AS occ,
                       SUM(CASE WHEN fan_state='UNKNOWN' OR light_state='UNKNOWN' THEN NULL
                                WHEN fan_state='ON' OR light_state='ON' THEN 1 ELSE 0 END) AS app_on,
                       SUM(CASE WHEN status IN ('CANDIDATE','ALERT') THEN 1 ELSE 0 END) AS waste_like,
                       SUM(CASE WHEN status='ALERT' THEN 1 ELSE 0 END) AS alert_s
                FROM records GROUP BY period ORDER BY period""", self.con,
        )
        alerts = pd.read_sql_query(
            f"SELECT substr(start_ts,1,{n}) AS period, COUNT(*) AS alerts FROM alerts GROUP BY period",
            self.con,
        )
        df = df.merge(alerts, on="period", how="left").fillna({"alerts": 0})
        df["occupied_min"] = df["occ"] * tick / 60
        df["appliance_on_min"] = df["app_on"] * tick / 60
        df["empty_and_running_min"] = df["waste_like"] * tick / 60
        df["alert_min"] = df["alert_s"] * tick / 60
        if period == "hour":
            df["period"] = df["period"] + ":00"
        return df[["period", "occupied_min", "appliance_on_min", "empty_and_running_min",
                   "alert_min", "alerts"]].round(2)
