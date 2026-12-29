"""Resolve the timetable facts surrounding a supplied local timestamp."""

from datetime import date, datetime, time

from .models import ScheduleContext, ScheduleException, Session, TimetableSlot, TimetableUpload
from .repository import Repository


class TimetableService:
    def __init__(self, repository: Repository, room_id: int = 1, cache_s: float = 0) -> None:
        if cache_s < 0:
            raise ValueError("cache_s must not be negative.")
        self.repository = repository
        self.room_id = room_id
        self.cache_s = cache_s
        self._cache_date: date | None = None
        self._cache_loaded_at: datetime | None = None
        self._cache_last_now: datetime | None = None
        self._cache_source = "none"
        self._cache_holiday = False
        self._cache_sessions: list[Session] = []

    def get_context(self, now: datetime) -> ScheduleContext:
        """Resolve sessions for ``now`` without consulting wall-clock time."""
        if now.tzinfo is not None:
            raise ValueError("TimetableService expects a naive local datetime.")
        if self._should_reload(now):
            self._load_day(now)
        self._cache_last_now = now

        day = now.date()
        sessions = self._cache_sessions
        current = next((item for item in sessions if item.start <= now < item.end), None)
        previous_candidates = [item for item in sessions if item.end <= now]
        next_candidates = [item for item in sessions if item.start > now]
        previous = max(previous_candidates, key=lambda item: item.end) if previous_candidates else None
        next_session = min(next_candidates, key=lambda item: item.start) if next_candidates else None
        since = (now - previous.end).total_seconds() / 60 if previous else None
        until = (next_session.start - now).total_seconds() / 60 if next_session else None

        return ScheduleContext(
            now=now,
            is_holiday=self._cache_holiday,
            current=current,
            previous=previous,
            next=next_session,
            minutes_since_previous_end=since,
            minutes_until_next_start=until,
            source=self._cache_source,
        )

    def get_weekly_slots(self, day: date) -> list[TimetableSlot]:
        """List base slots for a day so exception forms can target a stable slot ID."""
        upload = self._active_upload(day)
        if upload is None:
            return []
        return self.repository.list_slots(upload.upload_id, self.room_id, day.weekday())

    def _should_reload(self, now: datetime) -> bool:
        if self._cache_date != now.date() or self._cache_loaded_at is None:
            return True
        if self.cache_s == 0 or now < self._cache_loaded_at:
            return True
        if (now - self._cache_loaded_at).total_seconds() >= self.cache_s:
            return True
        if self._cache_last_now and now < self._cache_last_now:
            return True
        if self._cache_last_now:
            boundaries = (
                boundary for item in self._cache_sessions for boundary in (item.start, item.end)
            )
            if any(self._cache_last_now < boundary <= now for boundary in boundaries):
                return True
        return False

    def _load_day(self, now: datetime) -> None:
        day = now.date()
        upload = self._active_upload(day)
        exceptions = self.repository.list_exceptions(self.room_id, day.isoformat())
        holiday = any(item.type == "HOLIDAY" for item in exceptions)
        sessions: list[Session] = []

        if not holiday:
            slots = (
                self.repository.list_slots(upload.upload_id, self.room_id, now.weekday())
                if upload is not None else []
            )
            sessions = self._resolve_slots(day, slots, exceptions)
        sessions.sort(key=lambda item: (item.start, item.end, item.slot_id or ""))
        self._cache_date = day
        self._cache_loaded_at = now
        self._cache_source = "timetable" if upload is not None or exceptions else "none"
        self._cache_holiday = holiday
        self._cache_sessions = sessions

    def _active_upload(self, day: date) -> TimetableUpload | None:
        uploads = [upload for upload in self.repository.list_uploads() if _applies(upload, day)]
        return max(uploads, key=lambda item: (item.effective_from, item.uploaded_at)) if uploads else None

    def _resolve_slots(
        self,
        day: date,
        slots: list[TimetableSlot],
        exceptions: list[ScheduleException],
    ) -> list[Session]:
        by_slot: dict[str, list[ScheduleException]] = {}
        for item in exceptions:
            if item.slot_id:
                by_slot.setdefault(item.slot_id, []).append(item)
        cancelled = {item.slot_id for item in exceptions if item.type == "CANCELLED" and item.slot_id}
        resolved: list[Session] = []
        for slot in slots:
            if slot.slot_id in cancelled:
                continue
            slot_exceptions = by_slot.get(slot.slot_id, [])
            resolved.append(self._session(day, slot, slot_exceptions))

        for exception in exceptions:
            if exception.type == "EXTRA":
                resolved.append(self._exception_session(day, exception))
        return resolved

    def _session(
        self, day: date, slot: TimetableSlot, exceptions: list[ScheduleException]
    ) -> Session:
        subject_id, faculty_id, session_type = slot.subject_id, slot.faculty_id, slot.session_type
        start, end = slot.start, slot.end
        for exception in exceptions:
            if exception.type == "SUBSTITUTION":
                subject_id = exception.subject_id or subject_id
                faculty_id = exception.faculty_id
            if exception.type == "MODIFIED":
                start = exception.start or start
                end = exception.end or end
            session_type = exception.session_type or session_type
        return self._make_session(
            day, slot.slot_id, subject_id, faculty_id, session_type, start, end,
            bool(exceptions), ", ".join(item.type for item in exceptions) or None, slot.location,
        )

    def _exception_session(self, day: date, exception: ScheduleException) -> Session:
        if not exception.start or not exception.end or not exception.subject_id:
            raise ValueError(f"EXTRA exception {exception.exception_id} needs start, end, and subject_id.")
        return self._make_session(
            day, None, exception.subject_id, exception.faculty_id, exception.session_type or "OTHER",
            exception.start, exception.end, True, exception.type,
            "",
        )

    def _make_session(
        self, day: date, slot_id: str | None, subject_id: str, faculty_id: str | None,
        session_type: str, start: str, end: str, is_exception: bool, exception_type: str | None,
        location: str = "",
    ) -> Session:
        subject = self.repository.get_subject(subject_id)
        faculty = self.repository.get_faculty(faculty_id) if faculty_id else None
        return Session(
            slot_id=slot_id,
            subject=subject.subject_name if subject else subject_id,
            subject_code=subject.subject_code if subject else "",
            faculty_id=faculty_id,
            faculty_name=faculty.name if faculty else None,
            faculty_email=faculty.email if faculty else None,
            session_type=session_type,
            start=datetime.combine(day, _parse_time(start)),
            end=datetime.combine(day, _parse_time(end)),
            is_exception=is_exception,
            exception_type=exception_type,
            location=location,
        )


def _applies(upload: TimetableUpload, day: date) -> bool:
    day_text = day.isoformat()
    return (
        upload.status == "committed"
        and upload.effective_from <= day_text
        and (upload.effective_until is None or day_text <= upload.effective_until)
    )


def _parse_time(value: str) -> time:
    hour, minute = (int(part) for part in value.split(":"))
    return time(hour, minute)
