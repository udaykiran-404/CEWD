"""CEWD Streamlit dashboard, timetable administration, and alert history."""

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import date, datetime, time as local_time
from io import BytesIO
from uuid import uuid4

import streamlit as st
import yaml
from dotenv import load_dotenv

from store import Store
from timetable.importer import import_timetable, parse_and_validate
from timetable.models import ScheduleException
from timetable.repository import MongoRepository
from timetable.service import TimetableService

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


@st.cache_resource(show_spinner=False)
def _mongo_repository(uri: str, db_name: str):
    repository = MongoRepository(uri, db_name)
    repository.ensure_indexes()
    return repository


def _format_session(session) -> str:
    if session is None:
        return "None scheduled"
    faculty = session.faculty_name or "Faculty not assigned"
    location = f"; location: {session.location}" if getattr(session, "location", "") else ""
    return (
        f"{session.subject} ({session.session_type}) — {faculty}; "
        f"{session.start:%H:%M}–{session.end:%H:%M}{location}"
    )


def _format_slot(slot, repository) -> str:
    subject = repository.get_subject(slot.subject_id)
    subject_name = subject.subject_name if subject else slot.subject_id
    return f"{slot.start}-{slot.end} | {subject_name} | {slot.session_type}"


def _decode_snapshot(value):
    if not value:
        return None
    snapshot = json.loads(value)
    if not isinstance(snapshot, dict):
        raise ValueError("Responsible-session snapshot must be a JSON object.")
    return snapshot


@st.fragment(run_every=0.125)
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
    st.image(frame, caption="Live camera view (up to 8 FPS)")


st.set_page_config(page_title="CEWD", layout="wide")
with open(os.environ.get("CEWD_CONFIG", "config.yaml"), encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOTION_DIR = os.path.join(PROJECT_ROOT, "motion")
P = {
    key: value if os.path.isabs(value) else os.path.join(MOTION_DIR, value)
    for key, value in cfg["paths"].items()
}
db = Store(P["db"])
room = cfg["room"]
timetable_cfg = cfg.get("timetable") or {}
room_id = int(timetable_cfg.get("room_id", 1))

st.sidebar.header("CEWD")
auto = st.sidebar.checkbox("Auto refresh", value=True, key="auto")
every = st.sidebar.slider("Refresh every (s)", 1, 10, 1)
st.sidebar.caption(f"Room: {room}")

st.title("Classroom Energy Waste Detection")
rec = db.latest_record(room)
alert = db.open_alert_row(room)
record_time = datetime.fromisoformat(rec["ts"]) if rec and rec.get("ts") else None
configured_start = datetime.fromisoformat(cfg["video_start_datetime"])
default_date = record_time.date() if record_time else configured_start.date()

repository = None
mongo_uri = timetable_cfg.get("mongo_uri")
db_name = timetable_cfg.get("db_name")
if mongo_uri and db_name:
    try:
        repository = _mongo_repository(mongo_uri, db_name)
    except Exception as exc:
        st.error(f"Timetable database unavailable ({type(exc).__name__}); timetable tools are disabled.")
elif timetable_cfg.get("enabled"):
    st.warning("Timetable is enabled but MongoDB connection settings are missing.")

schedule_service = (
    TimetableService(repository, room_id=room_id, cache_s=0)
    if repository is not None else None
)
schedule_context = None
if schedule_service is not None and record_time is not None:
    try:
        schedule_context = schedule_service.get_context(record_time)
    except Exception as exc:
        st.error(f"Could not load schedule context ({type(exc).__name__}).")

# ---- red alert box / status banner ------------------------------------------------------
if alert:
    reasons = (alert.get("reasons") or "appliances").replace(",", " and ")
    st.markdown(
        f"<div style='background:#c62828;color:white;padding:18px;border-radius:8px;font-size:22px'>"
        f"<b>ALERT: possible energy waste in {room}</b><br>"
        f"<span style='font-size:16px'>Empty room, {reasons} still ON. "
        f"Since {alert['start_ts']}.</span></div>", unsafe_allow_html=True,
    )
elif rec and rec["status"] == "CANDIDATE":
    need = cfg["decision"]["alert_after_s"]
    st.markdown(
        f"<div style='background:#ef6c00;color:white;padding:14px;border-radius:8px;font-size:18px'>"
        f"Room empty with appliances ON for {rec['candidate_s']:.0f} s. Alert after {need} s.</div>",
        unsafe_allow_html=True,
    )
elif rec:
    st.markdown(
        "<div style='background:#2e7d32;color:white;padding:14px;border-radius:8px;"
        "font-size:18px'>No waste detected.</div>", unsafe_allow_html=True,
    )
else:
    st.info("No data yet. Start the worker first (py worker.py --video ...).")

# ---- camera view warning ----------------------------------------------------------------
if rec:
    try:
        det = json.loads(rec["fan_detail"])
        view = det.get("view", "OK") if isinstance(det, dict) else "OK"
    except (TypeError, json.JSONDecodeError):
        det, view = {}, "OK"
    if view in ("VIEW_CHANGED", "LOST"):
        st.warning(
            "Camera view problem: the fan regions no longer line up with the picture, so fan "
            "detection is unreliable (no fan-based alerts). Check or recalibrate the camera view."
        )
    elif view == "CORRECTED":
        st.info("Camera view has shifted slightly; it is being corrected automatically.")
    setup = det.get("setup", "SKIPPED") if isinstance(det, dict) else "SKIPPED"
    if setup == "ADJUSTED":
        st.warning(
            "Start-up check: the fan regions did not match the saved ones, so they were re-derived "
            "automatically (unconfirmed). Fan-based alerts are switched off until an admin confirms "
            "data/rois_auto.json."
        )
    elif setup == "FAILED":
        st.warning("Start-up check: the fans could not be found again. Fan state stays UNKNOWN.")
    elif setup == "PARTIAL":
        st.info("Start-up check: some saved fans were not found again and are disabled for this session.")

# ---- camera and current schedule ---------------------------------------------------------
if rec:
    columns = st.columns(5)
    columns[0].metric("Persons", rec["person_count"])
    columns[1].metric("Fan", rec["fan_state"])
    columns[2].metric("Light", rec["light_state"])
    columns[3].metric("Status", rec["status"])
    columns[4].metric("Time", rec["ts"][11:19])
    live_video(P["live_frame"])

st.subheader("Timetable")
if schedule_context is not None:
    st.caption(f"Schedule for room {room_id}, as of video time {schedule_context.now.isoformat()}")
    if schedule_context.is_holiday:
        st.warning("Holiday: no scheduled sessions today.")
    current_col, next_col = st.columns(2)
    with current_col:
        st.markdown("**Current session**")
        st.write(_format_session(schedule_context.current))
    with next_col:
        st.markdown("**Next session**")
        st.write(_format_session(schedule_context.next))
elif repository is None:
    st.info("Configure timetable MongoDB settings to view or manage sessions.")
elif record_time is None:
    st.info("Start the worker to show current and next sessions against its video clock.")
else:
    st.info("No committed timetable data is available for this date.")

# ---- timetable preview and commit --------------------------------------------------------
if repository is not None:
    st.subheader("Upload timetable")
    if not timetable_cfg.get("enabled"):
        st.caption("Worker timetable monitoring is disabled; uploaded data will not affect alerts until enabled.")
    uploaded_file = st.file_uploader("Excel workbook", type=("xlsx",), key="timetable_upload")
    effective_from = st.date_input("Effective from", value=default_date, key="effective_from")
    limit_effective = st.checkbox("Set an effective-until date", key="limit_effective")
    effective_until = None
    if limit_effective:
        effective_until = st.date_input(
            "Effective until", value=effective_from, key="effective_until",
        )

    if uploaded_file is not None:
        workbook_bytes = uploaded_file.getvalue()
        try:
            rows, errors, warnings = parse_and_validate(
                BytesIO(workbook_bytes), repository.faculty_names(),
            )
        except Exception as exc:
            rows, errors, warnings = [], [f"Could not parse workbook ({type(exc).__name__})."], []
        if errors:
            for error in errors:
                st.error(error)
        if warnings:
            for warning in warnings:
                st.warning(warning)
        if rows:
            st.dataframe([asdict(row) for row in rows], width="stretch")
        elif not errors:
            st.warning("The workbook contains no timetable rows.")

        valid_dates = effective_until is None or effective_until >= effective_from
        if not valid_dates:
            st.error("Effective-until date must not precede the effective-from date.")
        fingerprint = hashlib.sha256(workbook_bytes).hexdigest()
        import_key = (
            f"{fingerprint}:{effective_from.isoformat()}:"
            f"{effective_until.isoformat() if effective_until else ''}"
        )
        already_imported = st.session_state.get("last_timetable_import") == import_key
        if already_imported:
            st.success("This workbook and effective-date range have already been committed.")
        if st.button(
            "Commit timetable",
            disabled=bool(errors) or not rows or not valid_dates or already_imported,
            key="commit_timetable",
        ):
            uploaded_at = (
                record_time.isoformat()
                if record_time else datetime.combine(effective_from, local_time.min).isoformat()
            )
            stream = BytesIO(workbook_bytes)
            stream.name = uploaded_file.name
            try:
                result = import_timetable(
                    stream, repository, uploaded_at=uploaded_at,
                    effective_from=effective_from.isoformat(),
                    effective_until=effective_until.isoformat() if effective_until else None,
                    uploaded_by="dashboard", room_id=room_id,
                )
                if result["errors"]:
                    for error in result["errors"]:
                        st.error(error)
                elif result["committed"]:
                    st.session_state["last_timetable_import"] = import_key
                    st.success(f"Committed {len(result['rows'])} timetable rows.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Timetable commit failed ({type(exc).__name__}).")
    if "timetable_saved_message" in st.session_state:
        st.success(st.session_state.pop("timetable_saved_message"))

    # ---- one-off schedule exceptions -----------------------------------------------------
    st.subheader("Schedule exception")
    exception_date = st.date_input("Exception date", value=default_date, key="exception_date")
    exception_type = st.selectbox(
        "Exception type",
        ("HOLIDAY", "CANCELLED", "MODIFIED", "SUBSTITUTION", "EXTRA"),
        key="exception_type",
    )
    try:
        weekly_slots = schedule_service.get_weekly_slots(exception_date)
        subjects = repository.list_subjects()
        faculty_members = repository.list_faculty()
    except Exception as exc:
        st.error(f"Could not load exception form data ({type(exc).__name__}).")
        weekly_slots, subjects, faculty_members = [], [], []
    slot_types = {"CANCELLED", "MODIFIED", "SUBSTITUTION"}
    selected_slot = None
    if exception_type in slot_types:
        if weekly_slots:
            selected_slot = st.selectbox(
                "Weekly slot",
                weekly_slots,
                format_func=lambda slot: _format_slot(slot, repository),
                key="exception_slot",
            )
        else:
            st.warning("No weekly slots exist for the selected date.")

    exception_subject = None
    exception_faculty = None
    exception_session_type = None
    start_time = end_time = None
    if exception_type == "SUBSTITUTION":
        if subjects:
            exception_subject = st.selectbox(
                "Replacement subject", subjects,
                format_func=lambda item: f"{item.subject_name} ({item.subject_code})" if item.subject_code else item.subject_name,
                key="substitution_subject",
            )
        if faculty_members:
            exception_faculty = st.selectbox(
                "Replacement faculty", faculty_members,
                format_func=lambda item: item.name, key="substitution_faculty",
            )
    elif exception_type == "EXTRA":
        exception_subject = st.text_input("Subject name", key="extra_subject_name")
        subject_code = st.text_input("Subject code (optional)", key="extra_subject_code")
        if faculty_members:
            exception_faculty = st.selectbox(
                "Faculty (optional)", [None] + faculty_members,
                format_func=lambda item: item.name if item else "Unassigned",
                key="extra_faculty",
            )
        start_time = st.time_input("Start time", value=local_time(9, 0), key="extra_start")
        end_time = st.time_input("End time", value=local_time(10, 0), key="extra_end")
        exception_session_type = st.selectbox(
            "Session type", ("THEORY", "LAB", "BREAK", "OTHER"), key="extra_session_type",
        )
    elif exception_type == "MODIFIED":
        default_start = (
            local_time.fromisoformat(selected_slot.start)
            if selected_slot else local_time(9, 0)
        )
        default_end = (
            local_time.fromisoformat(selected_slot.end)
            if selected_slot else local_time(10, 0)
        )
        slot_key = selected_slot.slot_id if selected_slot else "none"
        start_time = st.time_input(
            "New start time", value=default_start, key=f"modified_start_{slot_key}",
        )
        end_time = st.time_input(
            "New end time", value=default_end, key=f"modified_end_{slot_key}",
        )

    remarks = st.text_input("Remarks", key="exception_remarks")
    can_save_exception = exception_type not in slot_types or selected_slot is not None
    if exception_type == "SUBSTITUTION":
        can_save_exception = can_save_exception and exception_subject is not None and exception_faculty is not None
    if exception_type == "EXTRA":
        can_save_exception = can_save_exception and bool(exception_subject.strip())

    if st.button("Save exception", disabled=not can_save_exception, key="save_exception"):
        if start_time is not None and end_time is not None and end_time <= start_time:
            st.error("Exception end time must be after its start time.")
        else:
            try:
                if exception_type == "EXTRA":
                    subject_record = repository.ensure_subject(exception_subject, subject_code)
                    subject_id = subject_record.subject_id
                    faculty_id = exception_faculty.faculty_id if exception_faculty else None
                elif exception_type == "SUBSTITUTION":
                    subject_id = exception_subject.subject_id
                    faculty_id = exception_faculty.faculty_id
                else:
                    subject_id = None
                    faculty_id = None
                exception = ScheduleException(
                    exception_id=str(uuid4()), room_id=room_id,
                    date=exception_date.isoformat(), type=exception_type,
                    slot_id=selected_slot.slot_id if selected_slot is not None else None,
                    start=start_time.strftime("%H:%M") if start_time else None,
                    end=end_time.strftime("%H:%M") if end_time else None,
                    subject_id=subject_id, faculty_id=faculty_id,
                    session_type=exception_session_type, remarks=remarks,
                )
                repository.add_exception(exception)
                st.session_state["timetable_saved_message"] = (
                    f"Saved {exception_type.lower()} exception for {exception_date.isoformat()}."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save exception ({type(exc).__name__}).")

    try:
        existing_exceptions = repository.list_exceptions(room_id, exception_date.isoformat())
    except Exception as exc:
        st.error(f"Could not load exceptions ({type(exc).__name__}).")
        existing_exceptions = []
    if existing_exceptions:
        st.caption("Exceptions already recorded for this date:")
        st.dataframe([asdict(item) for item in existing_exceptions], width="stretch")

# ---- alerts -----------------------------------------------------------------------------
st.subheader("Alerts")
alerts = db.recent_alerts(10)
if not alerts:
    st.write("No alerts yet.")
for alert_row in alerts:
    end = alert_row["end_ts"] or "still open"
    with st.expander(
        f"#{alert_row['id']}  {alert_row['start_ts']} to {end}  ({alert_row['reasons']})",
        expanded=(alert_row is alerts[0]),
    ):
        left, right = st.columns(2)
        if alert_row.get("snapshot_path") and os.path.exists(alert_row["snapshot_path"]):
            left.image(alert_row["snapshot_path"], caption="Snapshot when the alert opened")
        if alert_row.get("clip_path") and os.path.exists(alert_row["clip_path"]):
            right.image(alert_row["clip_path"], caption="Seconds before the alert (annotated)")
        st.caption(
            f"Status: {alert_row.get('status', 'PENDING')} | "
            f"Room ID: {alert_row.get('room_id', 1)} | "
            f"Recipient: {alert_row.get('recipient') or 'not assigned'}"
        )
        if alert_row.get("status") == "PENDING":
            if st.button(
                "Acknowledge alert", key=f"acknowledge_{alert_row['id']}",
            ):
                db.set_alert_status(alert_row["id"], "ACKNOWLEDGED")
                st.rerun()
        notifications = db.notifications_for_alert(alert_row["id"])
        if notifications:
            latest = notifications[0]
            st.caption(
                f"Notification: {latest['status']}"
                + (f" ({latest['error']})" if latest.get("error") else "")
            )
        snapshot_value = alert_row.get("responsible_session")
        if snapshot_value:
            try:
                snapshot = _decode_snapshot(snapshot_value)
            except (TypeError, ValueError):
                st.warning("The saved responsible-session snapshot is not a valid JSON object.")
            else:
                if snapshot:
                    st.markdown("**Responsible session snapshot**")
                    st.write(
                        f"{snapshot.get('subject', 'Unknown subject')} "
                        f"({snapshot.get('session_type', 'Unknown type')})"
                    )
                    st.write(
                        f"Faculty: {snapshot.get('faculty_name') or 'Unassigned'} "
                        f"({snapshot.get('faculty_email') or 'no email'})"
                    )
                    st.write(
                        f"Scheduled: {snapshot.get('start', 'unknown')} – "
                        f"{snapshot.get('end', 'unknown')}"
                    )
        if alert_row["close_reason"]:
            st.caption(f"Closed because: {alert_row['close_reason']}")

# ---- reports ----------------------------------------------------------------------------
st.subheader("Reports")
tab_hour, tab_day = st.tabs(["Per hour", "Per day"])
for tab, period in ((tab_hour, "hour"), (tab_day, "day")):
    with tab:
        report = db.report(period)
        if report.empty:
            st.write("No data yet.")
        else:
            st.bar_chart(
                report.set_index("period")[["occupied_min", "appliance_on_min", "empty_and_running_min"]]
            )
            st.dataframe(report, hide_index=True)
            st.caption(
                "occupied_min: a person was present. appliance_on_min: fan or light ON. "
                "empty_and_running_min: room empty with appliances ON (candidate + alert)."
            )

if auto:
    time.sleep(every)
    st.rerun()
