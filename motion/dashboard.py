"""Minimal CEWD dashboard (Streamlit). Reads the database written by worker.py.
  py -m streamlit run dashboard.py
"""
import json
import os
import time

import streamlit as st
import yaml

from camera_profiles import resolve_camera_profile
from store import Store

st.set_page_config(page_title="CEWD", layout="wide")
cfg = yaml.safe_load(open(os.environ.get("CEWD_CONFIG", "config.yaml")))
db = Store(cfg["paths"]["db"])
room = cfg["room"]
try:
    active_profile = resolve_camera_profile(cfg)["name"]
except (KeyError, ValueError) as exc:
    raise ValueError(f"Invalid camera profile configuration: {exc}") from exc

st.sidebar.header("CEWD")
auto = st.sidebar.checkbox("Auto refresh", value=True, key="auto")
every = st.sidebar.slider("Refresh every (s)", 1, 10, 2)
st.sidebar.caption(f"Room: {room}")

st.title("Classroom Energy Waste Detection")
rec = db.latest_record(room)
alert = db.open_alert_row(room)

fan_detail = {}
fan_detail_error = None
if rec:
    try:
        parsed_detail = json.loads(rec["fan_detail"] or "{}")
        if isinstance(parsed_detail, dict):
            fan_detail = parsed_detail
        elif isinstance(parsed_detail, list):
            fan_detail = {"states": parsed_detail}
    except json.JSONDecodeError as exc:
        fan_detail = {}
        fan_detail_error = str(exc)
view_status = fan_detail.get("view_status", "NOT_CONFIGURED")
st.sidebar.caption(f"Camera profile: {fan_detail.get('profile', active_profile)}")
if fan_detail_error:
    st.warning(f"Could not read camera profile details from the latest record: {fan_detail_error}")
if view_status in ("LOST", "VIEW_CHANGED") or (rec and rec["status"] == "VIEW_UNTRUSTED"):
    st.error(
        f"Camera view is untrusted ({view_status}). Fan decisions and alerts are suspended. "
        "Select the matching calibrated camera profile or recalibrate this view."
    )
elif view_status == "NOT_CONFIGURED":
    st.warning(
        "Camera stabilization is not configured for this profile. Small camera shifts may "
        "affect fan readings; substantial view changes require a separate calibrated profile."
    )


@st.fragment(run_every=0.1)
def live_video(path):
    try:
        with open(path, "rb") as frame_file:
            frame = frame_file.read()
    except FileNotFoundError:
        st.info("Waiting for the worker to write the first live frame.")
        return
    except PermissionError:
        # The worker replaces this file atomically. Windows can briefly deny
        # another reader while that replacement is in progress.
        return
    st.image(frame, caption="Live camera view (up to 10 FPS)", use_container_width=True)


# ---- red alert box / status banner ------------------------------------------------------
if alert:
    st.markdown(
        f"<div style='background:#c62828;color:white;padding:18px;border-radius:8px;font-size:22px'>"
        f"<b>ALERT: possible energy waste in {room}</b><br>"
        f"<span style='font-size:16px'>Empty room, {alert['reasons'].replace(',', ' and ')} still ON. "
        f"Since {alert['start_ts']}.</span></div>", unsafe_allow_html=True)
elif rec and rec["status"] == "CANDIDATE":
    need = cfg["decision"]["alert_after_s"]
    st.markdown(
        f"<div style='background:#ef6c00;color:white;padding:14px;border-radius:8px;font-size:18px'>"
        f"Room empty with appliances ON for {rec['candidate_s']:.0f} s. Alert after {need} s.</div>",
        unsafe_allow_html=True)
elif rec:
    if rec["status"] in ("VIEW_CHANGED", "VIEW_UNTRUSTED"):
        st.info("Detection is paused until a trusted camera view is available.")
    else:
        st.markdown("<div style='background:#2e7d32;color:white;padding:14px;border-radius:8px;"
                    "font-size:18px'>No waste detected.</div>", unsafe_allow_html=True)
else:
    st.info("No data yet. Start the worker first (py worker.py --video ...).")

# ---- live status ------------------------------------------------------------------------
if rec:
    c = st.columns(5)
    c[0].metric("Persons", rec["person_count"] if rec["person_count"] is not None else "Unknown")
    c[1].metric("Fan", rec["fan_state"])
    c[2].metric("Light", rec["light_state"])
    c[3].metric("Status", rec["status"])
    c[4].metric("Time", rec["ts"][11:19])
    live = cfg["paths"]["live_frame"]
    live_video(live)

# ---- alerts -----------------------------------------------------------------------------
st.subheader("Alerts")
alerts = db.recent_alerts(10)
if not alerts:
    st.write("No alerts yet.")
for al in alerts:
    end = al["end_ts"] or "still open"
    with st.expander(f"#{al['id']}  {al['start_ts']}  to  {end}  ({al['reasons']})", expanded=(al is alerts[0])):
        cols = st.columns(2)
        if al["snapshot_path"] and os.path.exists(al["snapshot_path"]):
            cols[0].image(al["snapshot_path"], caption="Snapshot when the alert opened")
        if al["clip_path"] and os.path.exists(al["clip_path"]):
            cols[1].image(al["clip_path"], caption="Seconds before the alert (annotated)")
        if al["close_reason"]:
            st.caption(f"Closed because: {al['close_reason']}")

# ---- reports ----------------------------------------------------------------------------
st.subheader("Reports")
tab_h, tab_d = st.tabs(["Per hour", "Per day"])
for tab, period in ((tab_h, "hour"), (tab_d, "day")):
    with tab:
        df = db.report(period)
        if df.empty:
            st.write("No data yet.")
        else:
            st.bar_chart(df.set_index("period")[["occupied_min", "appliance_on_min", "empty_and_running_min"]])
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption("occupied_min: a person was present. appliance_on_min: fan or light ON. "
                       "empty_and_running_min: room empty with appliances ON (candidate + alert).")

if auto:
    time.sleep(every)
    st.rerun()
