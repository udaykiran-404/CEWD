"""Timetable workbook tests. Run from time-table-interg with: py tests/test_timetable_importer.py"""
import os
import sys
import tempfile
from datetime import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openpyxl import Workbook, load_workbook

from timetable.importer import HEADERS, create_template, import_timetable, parse_and_validate
from timetable.repository import InMemoryRepository


def workbook(rows, headers=HEADERS):
    book = Workbook()
    sheet = book.active
    sheet.title = "Timetable"
    sheet.append(list(headers))
    for row in rows:
        sheet.append(row)
    return book


def bytes_for(book):
    from io import BytesIO
    stream = BytesIO()
    book.save(stream)
    stream.seek(0)
    stream.name = "test.xlsx"
    return stream


def valid_row(day="Thursday", start="14:00", end="15:00", subject="Mathematics", faculty="Dr Ada", kind="THEORY"):
    return [day, start, end, subject, faculty, kind, "MATH", "A", "ada@example.test", ""]


def test_template_round_trip_and_dropdowns():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "template.xlsx"
        create_template(path)
        book = load_workbook(path)
        assert book.sheetnames == ["Timetable", "Instructions"]
        sheet = book["Timetable"]
        assert tuple(cell.value for cell in sheet[1]) == HEADERS
        assert len(sheet.data_validations.dataValidation) == 2
        sheet.append(valid_row())
        stream = bytes_for(book)
        rows, errors, _ = parse_and_validate(stream)
        assert not errors and rows[0].day_of_week == 3 and rows[0].subject == "Mathematics"


def test_excel_times_fraction_and_text_times_normalize():
    row1 = valid_row(start=time(9, 30), end=10 / 24)
    row2 = valid_row(day="Mon", start="10:00 AM", end="11:00 AM", kind="LAB")
    rows, errors, _ = parse_and_validate(bytes_for(workbook([row1, row2])))
    assert not errors
    assert rows[0].start == "09:30" and rows[0].end == "10:00"
    assert rows[1].day_of_week == 0 and rows[1].start == "10:00"


def test_all_validation_errors_are_reported():
    bad_rows = [
        valid_row(day="Funday"),
        valid_row(start="not a time"),
        valid_row(start="15:00", end="14:00"),
        valid_row(kind="SEMINAR"),
        valid_row(faculty="", kind="LAB"),
    ]
    _, errors, _ = parse_and_validate(bytes_for(workbook(bad_rows)))
    assert any("bad day" in error for error in errors)
    assert any("bad time" in error for error in errors)
    assert any("end time must be after" in error for error in errors)
    assert any("unknown session type" in error for error in errors)
    assert any("faculty is required" in error for error in errors)


def test_missing_columns_and_overlaps_are_errors():
    _, missing, _ = parse_and_validate(bytes_for(workbook([], headers=("Day", "Subject"))))
    assert len(missing) == len(HEADERS[:6]) - 2
    rows, overlap, _ = parse_and_validate(bytes_for(workbook([
        valid_row(start="09:00", end="10:30"),
        valid_row(start="10:00", end="11:00"),
    ])))
    assert len(rows) == 2 and any("overlapping sessions" in error for error in overlap)


def test_back_to_back_long_late_and_similar_faculty_warnings():
    rows, errors, warnings = parse_and_validate(bytes_for(workbook([
        valid_row(start="05:30", end="10:00"),
        valid_row(start="10:00", end="22:30", faculty="Dr Adaa"),
    ])), existing_faculty=["Dr Ada"])
    assert not errors
    assert any("back-to-back" in warning for warning in warnings)
    assert any("longer than 4 hours" in warning for warning in warnings)
    assert any("outside 06:00-22:00" in warning for warning in warnings)
    assert any("similar to existing" in warning for warning in warnings)


def test_dry_run_and_invalid_import_do_not_write():
    repo = InMemoryRepository()
    original = (dict(repo.uploads), dict(repo.slots), dict(repo.subjects), dict(repo.faculties))
    dry_run = import_timetable(
        bytes_for(workbook([valid_row()])), repo, uploaded_at="2026-09-03T14:00:00",
        effective_from="2026-09-03", dry_run=True,
    )
    assert not dry_run["errors"] and not dry_run["committed"]
    invalid = import_timetable(
        bytes_for(workbook([valid_row(kind="WRONG")])), repo, uploaded_at="2026-09-03T14:00:00",
        effective_from="2026-09-03",
    )
    assert invalid["errors"]
    assert (repo.uploads, repo.slots, repo.subjects, repo.faculties) == original


def test_successful_import_stages_slots_then_commits():
    repo = InMemoryRepository()
    result = import_timetable(
        bytes_for(workbook([valid_row()])), repo, uploaded_at="2026-09-03T14:00:00",
        effective_from="2026-09-03",
    )
    assert result["committed"]
    upload = repo.uploads[result["upload_id"]]
    assert upload.status == "committed" and upload.row_count == 1
    assert len(repo.slots) == 1 and len(repo.subjects) == 1 and len(repo.faculties) == 1


def test_failed_persistence_rolls_back_upload_slots_and_new_entities():
    class FailingRepository(InMemoryRepository):
        def insert_slots(self, slots):
            super().insert_slots(slots)
            raise RuntimeError("simulated storage error")

    repo = FailingRepository()
    try:
        import_timetable(
            bytes_for(workbook([valid_row()])), repo, uploaded_at="2026-09-03T14:00:00",
            effective_from="2026-09-03",
        )
    except RuntimeError as error:
        assert str(error) == "simulated storage error"
    else:
        raise AssertionError("storage failure was hidden")
    assert not repo.uploads and not repo.slots and not repo.subjects and not repo.faculties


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
