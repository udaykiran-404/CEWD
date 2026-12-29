"""SQLite storage. One writer (worker) and one reader (dashboard)."""
import os
import sqlite3

import pandas as pd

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
  close_reason TEXT);
"""


class Store:
    def __init__(self, path, tick_s=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.con = sqlite3.connect(path, timeout=15, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        if tick_s is not None:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES('tick_s', ?)", (str(tick_s),))
        self.con.commit()

    # ---- writer side -------------------------------------------------------
    def reset(self):
        self.con.executescript("DELETE FROM records; DELETE FROM alerts;")
        self.con.commit()

    def add_record(self, r):
        self.con.execute(
            "INSERT INTO records(ts,video_t,room,person_count,occupied,light_state,fan_state,"
            "fan_detail,status,candidate_s,alert_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (r["ts"], r["video_t"], r["room"], r["person_count"],
             int(r["occupied"]) if r["occupied"] is not None else None,
             r["light_state"], r["fan_state"], r["fan_detail"], r["status"],
             r["candidate_s"], r["alert_id"]))
        self.con.commit()

    def open_alert(self, room, ts, video_t, reasons):
        cur = self.con.execute(
            "INSERT INTO alerts(room,start_ts,start_video_t,reasons) VALUES(?,?,?,?)",
            (room, ts, video_t, ",".join(reasons)))
        self.con.commit()
        return cur.lastrowid

    def set_alert_media(self, alert_id, snapshot, clip):
        self.con.execute("UPDATE alerts SET snapshot_path=?, clip_path=? WHERE id=?",
                         (snapshot, clip, alert_id))
        self.con.commit()

    def close_alert(self, alert_id, ts, video_t, reason):
        self.con.execute("UPDATE alerts SET end_ts=?, end_video_t=?, close_reason=? WHERE id=?",
                         (ts, video_t, reason, alert_id))
        self.con.commit()

    # ---- reader side -------------------------------------------------------
    def tick_s(self):
        row = self.con.execute("SELECT value FROM meta WHERE key='tick_s'").fetchone()
        return float(row["value"]) if row else 1.0

    def latest_record(self, room=None):
        q, a = "SELECT * FROM records", ()
        if room:
            q, a = q + " WHERE room=?", (room,)
        row = self.con.execute(q + " ORDER BY id DESC LIMIT 1", a).fetchone()
        return dict(row) if row else None

    def open_alert_row(self, room=None):
        q, a = "SELECT * FROM alerts WHERE end_ts IS NULL", ()
        if room:
            q, a = q + " AND room=?", (room,)
        row = self.con.execute(q + " ORDER BY id DESC LIMIT 1", a).fetchone()
        return dict(row) if row else None

    def recent_alerts(self, limit=10):
        rows = self.con.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def report(self, period="hour"):
        """Minutes per hour or per day, from the 1-record-per-tick table."""
        n = 13 if period == "hour" else 10
        tick = self.tick_s()
        df = pd.read_sql_query(
            f"""SELECT substr(ts,1,{n}) AS period,
                       SUM(occupied) AS occ,
                       SUM(CASE WHEN fan_state='UNKNOWN' OR light_state='UNKNOWN' THEN NULL
                                WHEN fan_state='ON' OR light_state='ON' THEN 1 ELSE 0 END) AS app_on,
                       SUM(CASE WHEN status IN ('CANDIDATE','ALERT') THEN 1 ELSE 0 END) AS waste_like,
                       SUM(CASE WHEN status='ALERT' THEN 1 ELSE 0 END) AS alert_s
                FROM records GROUP BY period ORDER BY period""", self.con)
        al = pd.read_sql_query(
            f"SELECT substr(start_ts,1,{n}) AS period, COUNT(*) AS alerts FROM alerts GROUP BY period",
            self.con)
        df = df.merge(al, on="period", how="left").fillna({"alerts": 0})
        df["occupied_min"] = df["occ"] * tick / 60
        df["appliance_on_min"] = df["app_on"] * tick / 60
        df["empty_and_running_min"] = df["waste_like"] * tick / 60
        df["alert_min"] = df["alert_s"] * tick / 60
        if period == "hour":
            df["period"] = df["period"] + ":00"
        return df[["period", "occupied_min", "appliance_on_min", "empty_and_running_min",
                   "alert_min", "alerts"]].round(2)
