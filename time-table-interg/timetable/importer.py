"""Excel template creation, validation, and staged timetable imports."""

from dataclasses import dataclass
from datetime import date, datetime, time
from difflib import get_close_matches
from pathlib import Path
from typing import BinaryIO, Iterable
from uuid import uuid4

from .models import TimetableSlot, TimetableUpload
from .repository import Repository, normalize_name

HEADERS = (
    "Day", "Start Time", "End Time", "Subject", "Faculty", "Session Type",
    "Subject Code", "Batch/Section", "Faculty Email", "Remarks", "Location",
    "Alternative Group",
)
REQUIRED = ("Day", "Start Time", "End Time", "Subject", "Faculty", "Session Type")
DAYS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2, "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4, "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
SESSION_TYPES = {"THEORY", "LAB", "BREAK", "OTHER"}


@dataclass(frozen=True)
class ImportRow:
    day_of_week: int
    start: str
    end: str
    subject: str
    faculty: str
    session_type: str
    subject_code: str = ""
    batch_or_section: str = ""
    faculty_email: str = ""
    remarks: str = ""
    row_number: int = 0
    location: str = ""
    alternative_group: str = ""


def create_template(path: str | Path) -> None:
    """Create a workbook with validated data-entry columns and separate guidance."""
    try:
        from openpyxl import Workbook
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError as exc:
        raise RuntimeError("Excel templates require openpyxl; install time-table-interg/requirements.txt.") from exc

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Timetable"
    sheet.append(HEADERS)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = f"A1:{chr(64 + len(HEADERS))}1"
    for column, width in enumerate((16, 15, 15, 26, 26, 18, 18, 20, 28, 32, 24, 22), start=1):
        sheet.column_dimensions[chr(64 + column)].width = width
    day_validation = DataValidation(type="list", formula1='"Monday,Tuesday,Wednesday,Thursday,Friday,Saturday,Sunday"')
    type_validation = DataValidation(type="list", formula1='"THEORY,LAB,BREAK,OTHER"')
    sheet.add_data_validation(day_validation)
    sheet.add_data_validation(type_validation)
    day_validation.add("A2:A1000")
    type_validation.add("F2:F1000")

    instructions = workbook.create_sheet("Instructions")
    instructions.append(["Timetable import instructions"])
    instructions.append(["Enter one weekly session per row on the Timetable sheet."])
    instructions.append(["Times may be Excel time cells or text such as 10:00 or 10:00 AM."])
    instructions.append(["Day accepts full English names and three-letter abbreviations."])
    instructions.append(["Session Type must be THEORY, LAB, BREAK, or OTHER."])
    instructions.append(["Faculty is required for THEORY and LAB."])
    instructions.append(["Example: Monday | 09:00 | 10:00 | Mathematics | A. Teacher | THEORY"])
    instructions.append(["Example: Monday | 10:00 | 10:15 | Break | | BREAK"])
    workbook.save(path)


def parse_and_validate(
    file: str | Path | BinaryIO,
    existing_faculty: Iterable[str] = (),
) -> tuple[list[ImportRow], list[str], list[str]]:
    """Parse workbook rows without mutating any repository."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Excel imports require openpyxl; install time-table-interg/requirements.txt.") from exc

    workbook = load_workbook(file, data_only=True, read_only=True)
    if "Timetable" not in workbook.sheetnames:
        workbook.close()
        return [], ["Missing 'Timetable' sheet."], []
    sheet = workbook["Timetable"]
    header_values = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), ())
    columns = {str(value).strip(): index for index, value in enumerate(header_values) if value is not None}
    missing = [name for name in REQUIRED if name not in columns]
    if missing:
        workbook.close()
        return [], [f"Missing column: {name}." for name in missing], []

    rows: list[ImportRow] = []
    errors: list[str] = []
    warnings: list[str] = []
    for row_number, values in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
        if not any(value is not None and str(value).strip() for value in values):
            continue
        raw = {name: _cell(values, index) for name, index in columns.items()}
        try:
            day = _parse_day(raw.get("Day"))
        except ValueError as exc:
            errors.append(f"Row {row_number}: {exc}")
            continue
        try:
            start = _parse_time(raw.get("Start Time"))
            end = _parse_time(raw.get("End Time"))
        except ValueError as exc:
            errors.append(f"Row {row_number}: {exc}")
            continue
        if end <= start:
            errors.append(f"Row {row_number}: end time must be after start time.")
            continue

        session_type = _text(raw.get("Session Type")).upper()
        if session_type not in SESSION_TYPES:
            errors.append(f"Row {row_number}: unknown session type {session_type or '(blank)'!r}.")
            continue
        faculty = " ".join(_text(raw.get("Faculty")).split())
        if session_type in {"THEORY", "LAB"} and not faculty:
            errors.append(f"Row {row_number}: faculty is required for {session_type}.")
            continue
        subject = " ".join(_text(raw.get("Subject")).split())
        if not subject:
            errors.append(f"Row {row_number}: subject is required.")
            continue

        item = ImportRow(
            day_of_week=day, start=start, end=end, subject=subject, faculty=faculty,
            session_type=session_type, subject_code=_text(raw.get("Subject Code")),
            batch_or_section=_text(raw.get("Batch/Section")),
            faculty_email=_text(raw.get("Faculty Email")), remarks=_text(raw.get("Remarks")),
            row_number=row_number,
            location=_text(raw.get("Location")),
            alternative_group=_text(raw.get("Alternative Group")),
        )
        rows.append(item)
        _row_warnings(item, warnings)

    _overlap_warnings(rows, errors, warnings)
    existing = [name for name in existing_faculty if name and normalize_name(name)]
    for item in rows:
        if item.faculty and existing:
            matches = get_close_matches(
                normalize_name(item.faculty), [normalize_name(name) for name in existing],
                n=1, cutoff=0.82,
            )
            if matches and matches[0] != normalize_name(item.faculty):
                matched_name = next(name for name in existing if normalize_name(name) == matches[0])
                warnings.append(
                    f"Row {item.row_number}: faculty {item.faculty!r} is similar to existing {matched_name!r}."
                )
    workbook.close()
    return rows, errors, warnings


def import_timetable(
    file: str | Path | BinaryIO,
    repository: Repository,
    *,
    uploaded_at: str,
    effective_from: str,
    effective_until: str | None = None,
    uploaded_by: str = "",
    room_id: int = 1,
    dry_run: bool = False,
) -> dict:
    """Validate first, then stage, insert, and publish one upload."""
    _validate_date(effective_from, "effective_from")
    if effective_until is not None:
        _validate_date(effective_until, "effective_until")
        if effective_until < effective_from:
            raise ValueError("effective_until must not precede effective_from.")
    filename = Path(getattr(file, "name", file if isinstance(file, (str, Path)) else "upload.xlsx")).name
    rows, errors, warnings = parse_and_validate(file, repository.faculty_names())
    result = {"rows": rows, "errors": errors, "warnings": warnings, "upload_id": None, "committed": False}
    if errors or dry_run:
        return result

    upload_id = str(uuid4())
    upload = TimetableUpload(
        upload_id=upload_id, filename=filename, uploaded_at=uploaded_at,
        uploaded_by=uploaded_by, effective_from=effective_from, effective_until=effective_until,
        row_count=len(rows), status="staged",
    )
    slots: list[TimetableSlot] = []
    new_subjects: set[str] = set()
    new_faculty: set[str] = set()
    try:
        for item in rows:
            subject_found = repository.find_subject(item.subject, item.subject_code)
            subject = repository.ensure_subject(item.subject, item.subject_code)
            if subject_found is None:
                new_subjects.add(subject.subject_id)
            faculty = None
            if item.faculty:
                faculty_found = repository.find_faculty(item.faculty)
                faculty = repository.ensure_faculty(item.faculty, item.faculty_email)
                if faculty_found is None:
                    new_faculty.add(faculty.faculty_id)
            slots.append(TimetableSlot(
                slot_id=str(uuid4()), upload_id=upload_id, room_id=room_id, day_of_week=item.day_of_week,
                start=item.start, end=item.end, subject_id=subject.subject_id,
                faculty_id=faculty.faculty_id if faculty else None, session_type=item.session_type,
                batch_or_section=item.batch_or_section, remarks=item.remarks,
                location=item.location,
                alternative_group=item.alternative_group,
            ))
        repository.stage_upload(upload)
        repository.insert_slots(slots)
        repository.commit_upload(upload_id)
    except Exception:
        repository.discard_upload(upload_id)
        repository.remove_unreferenced_entities(new_subjects, new_faculty)
        raise
    result.update({"upload_id": upload_id, "committed": True})
    return result


def _cell(values: tuple, index: int):
    return values[index] if index < len(values) else None


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _parse_day(value) -> int:
    day = _text(value).casefold().rstrip(".")
    if day not in DAYS:
        raise ValueError(f"bad day {day or '(blank)'!r}.")
    return DAYS[day]


def _parse_time(value) -> str:
    if isinstance(value, datetime):
        value = value.time()
    if isinstance(value, time):
        return f"{value.hour:02d}:{value.minute:02d}"
    if isinstance(value, (int, float)):
        if not 0 <= value < 1:
            raise ValueError(f"bad time {value!r}.")
        minutes = min(24 * 60 - 1, round(value * 24 * 60))
        return f"{minutes // 60:02d}:{minutes % 60:02d}"
    text = _text(value)
    for format_string in ("%H:%M", "%I:%M %p", "%I %p", "%H:%M:%S"):
        try:
            parsed = datetime.strptime(text.upper(), format_string).time()
            return f"{parsed.hour:02d}:{parsed.minute:02d}"
        except ValueError:
            continue
    raise ValueError(f"bad time {text or '(blank)'!r}.")


def _row_warnings(item: ImportRow, warnings: list[str]) -> None:
    start = _minutes(item.start)
    end = _minutes(item.end)
    if end - start > 4 * 60:
        warnings.append(f"Row {item.row_number}: session is longer than 4 hours.")
    if start < 6 * 60 or end > 22 * 60:
        warnings.append(f"Row {item.row_number}: time is outside 06:00-22:00.")


def _overlap_warnings(rows: list[ImportRow], errors: list[str], warnings: list[str]) -> None:
    by_day: dict[int, list[ImportRow]] = {}
    for item in rows:
        by_day.setdefault(item.day_of_week, []).append(item)
    for day_rows in by_day.values():
        ordered = sorted(day_rows, key=lambda item: (_minutes(item.start), _minutes(item.end)))
        previous: ImportRow | None = None
        for item in ordered:
            overlaps = previous and _minutes(item.start) < _minutes(previous.end)
            same_alternative_group = (
                previous
                and item.alternative_group
                and item.alternative_group == previous.alternative_group
            )
            if overlaps and not same_alternative_group:
                errors.append(f"Rows {previous.row_number} and {item.row_number}: overlapping sessions on the same day.")
            elif previous and _minutes(item.start) == _minutes(previous.end):
                warnings.append(f"Rows {previous.row_number} and {item.row_number}: sessions are back-to-back.")
            if previous is None or _minutes(item.end) > _minutes(previous.end):
                previous = item


def _minutes(value: str) -> int:
    hour, minute = (int(part) for part in value.split(":"))
    return hour * 60 + minute


def _validate_date(value: str, field: str) -> None:
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be in YYYY-MM-DD format.") from exc
