"""Typed timetable records shared by persistence and schedule resolution."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Room:
    room_id: int
    room_name: str
    room_type: str
    camera_source: str = ""
    active: bool = True
    authority_emails: list[str] | None = None


@dataclass(frozen=True)
class TimetableUpload:
    upload_id: str
    filename: str
    uploaded_at: str
    uploaded_by: str
    effective_from: str
    effective_until: str | None
    row_count: int
    status: str


@dataclass(frozen=True)
class TimetableSlot:
    slot_id: str
    upload_id: str
    room_id: int
    day_of_week: int
    start: str
    end: str
    subject_id: str
    faculty_id: str | None
    session_type: str
    batch_or_section: str = ""
    remarks: str = ""
    location: str = ""
    alternative_group: str = ""


@dataclass(frozen=True)
class ScheduleException:
    exception_id: str
    room_id: int
    date: str
    type: str
    slot_id: str | None = None
    start: str | None = None
    end: str | None = None
    subject_id: str | None = None
    faculty_id: str | None = None
    session_type: str | None = None
    remarks: str = ""


@dataclass(frozen=True)
class Subject:
    subject_id: str
    subject_name: str
    subject_code: str = ""
    subject_type: str = ""


@dataclass(frozen=True)
class Faculty:
    faculty_id: str
    name: str
    name_key: str
    email: str = ""
    department: str = ""
    active: bool = True


@dataclass(frozen=True)
class Session:
    slot_id: str | None
    subject: str
    subject_code: str
    faculty_id: str | None
    faculty_name: str | None
    faculty_email: str | None
    session_type: str
    start: datetime
    end: datetime
    is_exception: bool
    exception_type: str | None
    location: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready session facts; local times remain timezone-naive."""
        return {
            "slot_id": self.slot_id,
            "subject": self.subject,
            "subject_code": self.subject_code,
            "faculty_id": self.faculty_id,
            "faculty_name": self.faculty_name,
            "faculty_email": self.faculty_email,
            "session_type": self.session_type,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "is_exception": self.is_exception,
            "exception_type": self.exception_type,
            "location": self.location,
        }


@dataclass(frozen=True)
class ScheduleContext:
    now: datetime
    is_holiday: bool
    current: Session | None
    previous: Session | None
    next: Session | None
    minutes_since_previous_end: float | None
    minutes_until_next_start: float | None
    source: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the context without converting local schedule times to UTC."""
        return {
            "now": self.now.isoformat(),
            "is_holiday": self.is_holiday,
            "current": self.current.to_dict() if self.current else None,
            "previous": self.previous.to_dict() if self.previous else None,
            "next": self.next.to_dict() if self.next else None,
            "minutes_since_previous_end": self.minutes_since_previous_end,
            "minutes_until_next_start": self.minutes_until_next_start,
            "source": self.source,
        }
