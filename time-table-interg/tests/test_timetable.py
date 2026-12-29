"""Timetable resolution tests. Run from time-table-interg with: py tests/test_timetable.py"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from timetable.models import ScheduleException, Subject, Faculty, TimetableSlot, TimetableUpload
from timetable.repository import InMemoryRepository
from timetable.service import TimetableService


def fixture():
    repo = InMemoryRepository()
    repo.subjects["math"] = Subject("math", "Mathematics", "MATH")
    repo.subjects["physics"] = Subject("physics", "Physics", "PHY")
    repo.faculties["f1"] = Faculty("f1", "Dr Ada", "dr ada", "ada@example.test")
    repo.faculties["f2"] = Faculty("f2", "Dr Grace", "dr grace", "grace@example.test")
    repo.uploads["u1"] = TimetableUpload("u1", "weekly.xlsx", "2026-01-01T00:00:00", "", "2026-01-01", None, 4, "committed")
    return repo


def add_slot(repo, slot_id, day=3, start="14:00", end="15:00", subject="math", faculty="f1", kind="THEORY", upload="u1"):
    repo.slots[slot_id] = TimetableSlot(
        slot_id, upload, 1, day, start, end, subject, faculty, kind,
    )


def test_start_inclusive_end_exclusive_and_back_to_back():
    repo = fixture()
    add_slot(repo, "one", start="14:00", end="14:30")
    add_slot(repo, "two", start="14:30", end="15:00", subject="physics", faculty="f2")
    service = TimetableService(repo)
    assert service.get_context(datetime(2026, 9, 3, 14, 0)).current.slot_id == "one"
    boundary = service.get_context(datetime(2026, 9, 3, 14, 30))
    assert boundary.current.slot_id == "two"
    assert boundary.previous.slot_id == "one"
    assert service.get_context(datetime(2026, 9, 3, 15, 0)).current is None


def test_gaps_previous_next_and_weekday_mapping():
    repo = fixture()
    add_slot(repo, "before", start="13:00", end="14:00")
    add_slot(repo, "after", start="16:00", end="17:00")
    context = TimetableService(repo).get_context(datetime(2026, 9, 3, 15, 0))
    assert context.current is None and context.previous.slot_id == "before" and context.next.slot_id == "after"
    assert context.minutes_since_previous_end == 60
    assert context.minutes_until_next_start == 60
    assert TimetableService(repo).get_context(datetime(2026, 9, 4, 15, 0)).current is None


def test_no_schedule_data_and_staged_upload_are_ignored():
    repo = InMemoryRepository()
    assert TimetableService(repo).get_context(datetime(2026, 9, 3, 14, 30)).source == "none"
    repo.uploads["staged"] = TimetableUpload("staged", "new.xlsx", "", "", "2026-01-01", None, 1, "staged")
    add_slot(repo, "staged-slot", upload="staged")
    assert TimetableService(repo).get_context(datetime(2026, 9, 3, 14, 30)).current is None


def test_effective_date_versioning_and_until():
    repo = fixture()
    repo.uploads["new"] = TimetableUpload("new", "new.xlsx", "2026-03-01T10:00:00", "", "2026-09-01", "2026-09-10", 1, "committed")
    add_slot(repo, "old-slot", start="14:00", end="15:00")
    add_slot(repo, "new-slot", start="15:00", end="16:00", upload="new")
    service = TimetableService(repo)
    assert service.get_context(datetime(2026, 8, 27, 14, 30)).current.slot_id == "old-slot"
    assert service.get_context(datetime(2026, 9, 3, 15, 30)).current.slot_id == "new-slot"
    assert service.get_context(datetime(2026, 9, 17, 14, 30)).current.slot_id == "old-slot"


def test_holiday_removes_sessions():
    repo = fixture()
    add_slot(repo, "one")
    repo.add_exception(ScheduleException("e1", 1, "2026-09-03", "HOLIDAY"))
    context = TimetableService(repo).get_context(datetime(2026, 9, 3, 14, 30))
    assert context.is_holiday and context.current is None


def test_cancelled_slot_is_removed():
    repo = fixture()
    add_slot(repo, "one")
    repo.add_exception(ScheduleException("e1", 1, "2026-09-03", "CANCELLED", slot_id="one"))
    assert TimetableService(repo).get_context(datetime(2026, 9, 3, 14, 30)).current is None


def test_modified_times_override_slot():
    repo = fixture()
    add_slot(repo, "one")
    repo.add_exception(ScheduleException(
        "e1", 1, "2026-09-03", "MODIFIED", slot_id="one", start="15:00", end="16:00",
    ))
    context = TimetableService(repo).get_context(datetime(2026, 9, 3, 15, 30))
    assert context.current.start.hour == 15 and context.current.is_exception


def test_substitution_overrides_subject_and_faculty():
    repo = fixture()
    add_slot(repo, "one")
    repo.add_exception(ScheduleException(
        "e1", 1, "2026-09-03", "SUBSTITUTION", slot_id="one",
        subject_id="physics", faculty_id="f2",
    ))
    session = TimetableService(repo).get_context(datetime(2026, 9, 3, 14, 30)).current
    assert session.subject == "Physics" and session.faculty_name == "Dr Grace"


def test_extra_session_and_break_are_resolved():
    repo = fixture()
    add_slot(repo, "break", start="14:00", end="14:15", kind="BREAK")
    repo.add_exception(ScheduleException(
        "e1", 1, "2026-09-03", "EXTRA", start="15:00", end="16:00", subject_id="physics",
        faculty_id="f2", session_type="LAB",
    ))
    service = TimetableService(repo)
    assert service.get_context(datetime(2026, 9, 3, 14, 5)).current.session_type == "BREAK"
    extra = service.get_context(datetime(2026, 9, 3, 15, 30)).current
    assert extra.is_exception and extra.exception_type == "EXTRA" and extra.subject == "Physics"


def test_extra_session_is_resolved_without_a_weekly_upload():
    repo = fixture()
    repo.uploads.clear()
    repo.add_exception(ScheduleException(
        "extra", 1, "2026-09-03", "EXTRA", start="15:00", end="16:00",
        subject_id="physics", faculty_id="f2", session_type="LAB",
    ))
    context = TimetableService(repo).get_context(datetime(2026, 9, 3, 15, 30))
    assert context.source == "timetable"
    assert context.current.subject == "Physics"


def test_modified_and_substitution_exceptions_compose():
    repo = fixture()
    add_slot(repo, "one")
    repo.add_exception(ScheduleException(
        "modified", 1, "2026-09-03", "MODIFIED", slot_id="one", start="15:00", end="16:00",
    ))
    repo.add_exception(ScheduleException(
        "substitute", 1, "2026-09-03", "SUBSTITUTION", slot_id="one",
        subject_id="physics", faculty_id="f2",
    ))
    session = TimetableService(repo).get_context(datetime(2026, 9, 3, 15, 30)).current
    assert session.subject == "Physics" and session.faculty_name == "Dr Grace"
    assert session.start.hour == 15 and session.is_exception


def test_back_to_back_upload_tie_uses_latest_uploaded_at():
    repo = fixture()
    repo.uploads["tie"] = TimetableUpload("tie", "tie.xlsx", "2026-02-01T00:00:00", "", "2026-01-01", None, 1, "committed")
    add_slot(repo, "tie-slot", start="16:00", end="17:00", upload="tie")
    context = TimetableService(repo).get_context(datetime(2026, 9, 3, 16, 30))
    assert context.current.slot_id == "tie-slot"


def test_timezone_aware_now_is_rejected():
    try:
        TimetableService(InMemoryRepository()).get_context(datetime.fromisoformat("2026-09-03T14:00:00+05:30"))
    except ValueError:
        return
    raise AssertionError("timezone-aware time was accepted")


def test_context_cache_refreshes_on_session_boundaries_and_timeout():
    class CountingRepository(InMemoryRepository):
        def __init__(self):
            super().__init__()
            self.upload_reads = 0

        def list_uploads(self):
            self.upload_reads += 1
            return super().list_uploads()

    repo = CountingRepository()
    seeded = fixture()
    repo.uploads = seeded.uploads
    repo.slots = seeded.slots
    repo.subjects = seeded.subjects
    repo.faculties = seeded.faculties
    add_slot(repo, "one", start="14:00", end="15:00")
    service = TimetableService(repo, cache_s=3600)
    before = service.get_context(datetime(2026, 9, 3, 13, 59, 59))
    assert before.current is None and before.next.slot_id == "one"
    assert service.get_context(datetime(2026, 9, 3, 14, 0)).current.slot_id == "one"
    assert service.get_context(datetime(2026, 9, 3, 14, 0, 10)).current.slot_id == "one"
    assert service.get_context(datetime(2026, 9, 3, 15, 0)).previous.slot_id == "one"
    assert repo.upload_reads == 3

    expiring = TimetableService(repo, cache_s=30)
    expiring.get_context(datetime(2026, 9, 3, 12, 0))
    expiring.get_context(datetime(2026, 9, 3, 12, 1))
    assert repo.upload_reads == 5


def test_repository_lists_reference_data_and_active_weekday_slots():
    repo = fixture()
    add_slot(repo, "thu-slot", day=3)
    add_slot(repo, "fri-slot", day=4)
    repo.faculties["inactive"] = Faculty("inactive", "Former Faculty", "former faculty", active=False)
    slots = TimetableService(repo).get_weekly_slots(datetime(2026, 9, 3).date())
    assert [item.slot_id for item in slots] == ["thu-slot"]
    assert {item.subject_id for item in repo.list_subjects()} == {"math", "physics"}
    assert [item.name for item in repo.list_faculty()] == ["Dr Ada", "Dr Grace"]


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
