"""Repository boundary for timetable persistence."""

from abc import ABC, abstractmethod
from dataclasses import asdict
from uuid import uuid4

from .models import Faculty, Room, ScheduleException, Subject, TimetableSlot, TimetableUpload


def normalize_name(name: str) -> str:
    """Create the stable faculty key used by both repositories."""
    return " ".join(name.casefold().split())


class Repository(ABC):
    """Persistence contract consumed by the importer and timetable service."""

    @abstractmethod
    def get_room(self, room_id: int) -> Room | None:
        raise NotImplementedError

    @abstractmethod
    def save_room(self, room: Room) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_uploads(self) -> list[TimetableUpload]:
        raise NotImplementedError

    @abstractmethod
    def list_subjects(self) -> list[Subject]:
        raise NotImplementedError

    @abstractmethod
    def list_faculty(self, active_only: bool = True) -> list[Faculty]:
        raise NotImplementedError

    @abstractmethod
    def list_slots(self, upload_id: str, room_id: int, day_of_week: int) -> list[TimetableSlot]:
        raise NotImplementedError

    @abstractmethod
    def list_exceptions(self, room_id: int, date: str) -> list[ScheduleException]:
        raise NotImplementedError

    @abstractmethod
    def add_exception(self, exception: ScheduleException) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_subject(self, subject_id: str) -> Subject | None:
        raise NotImplementedError

    @abstractmethod
    def get_faculty(self, faculty_id: str) -> Faculty | None:
        raise NotImplementedError

    @abstractmethod
    def faculty_names(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def find_subject(self, name: str, code: str = "") -> Subject | None:
        raise NotImplementedError

    @abstractmethod
    def find_faculty(self, name: str) -> Faculty | None:
        raise NotImplementedError

    @abstractmethod
    def ensure_subject(self, name: str, code: str = "") -> Subject:
        raise NotImplementedError

    @abstractmethod
    def ensure_faculty(self, name: str, email: str = "") -> Faculty:
        raise NotImplementedError

    @abstractmethod
    def stage_upload(self, upload: TimetableUpload) -> None:
        raise NotImplementedError

    @abstractmethod
    def insert_slots(self, slots: list[TimetableSlot]) -> None:
        raise NotImplementedError

    @abstractmethod
    def commit_upload(self, upload_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def discard_upload(self, upload_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def remove_unreferenced_entities(self, subject_ids: set[str], faculty_ids: set[str]) -> None:
        raise NotImplementedError

    def ensure_indexes(self) -> None:
        """Repositories without index management have nothing to do."""


class InMemoryRepository(Repository):
    """Small deterministic repository used in unit tests and local previews."""

    def __init__(self) -> None:
        self.rooms: dict[int, Room] = {}
        self.uploads: dict[str, TimetableUpload] = {}
        self.slots: dict[str, TimetableSlot] = {}
        self.exceptions: list[ScheduleException] = []
        self.subjects: dict[str, Subject] = {}
        self.faculties: dict[str, Faculty] = {}

    def get_room(self, room_id: int) -> Room | None:
        return self.rooms.get(room_id)

    def save_room(self, room: Room) -> None:
        self.rooms[room.room_id] = room

    def list_uploads(self) -> list[TimetableUpload]:
        return list(self.uploads.values())

    def list_subjects(self) -> list[Subject]:
        return list(self.subjects.values())

    def list_faculty(self, active_only: bool = True) -> list[Faculty]:
        return [
            item for item in self.faculties.values()
            if not active_only or item.active
        ]

    def list_slots(self, upload_id: str, room_id: int, day_of_week: int) -> list[TimetableSlot]:
        return [
            item for item in self.slots.values()
            if item.upload_id == upload_id and item.room_id == room_id
            and item.day_of_week == day_of_week
        ]

    def list_exceptions(self, room_id: int, date: str) -> list[ScheduleException]:
        return [item for item in self.exceptions if item.room_id == room_id and item.date == date]

    def add_exception(self, exception: ScheduleException) -> None:
        if any(item.exception_id == exception.exception_id for item in self.exceptions):
            raise ValueError(f"Exception already exists: {exception.exception_id}")
        self.exceptions.append(exception)

    def get_subject(self, subject_id: str) -> Subject | None:
        return self.subjects.get(subject_id)

    def get_faculty(self, faculty_id: str) -> Faculty | None:
        return self.faculties.get(faculty_id)

    def faculty_names(self) -> list[str]:
        return [faculty.name for faculty in self.faculties.values() if faculty.active]

    def find_subject(self, name: str, code: str = "") -> Subject | None:
        key = code.strip().casefold() or " ".join(name.casefold().split())
        for subject in self.subjects.values():
            subject_key = subject.subject_code.casefold() or " ".join(subject.subject_name.casefold().split())
            if subject_key == key:
                return subject
        return None

    def find_faculty(self, name: str) -> Faculty | None:
        key = normalize_name(name)
        return next((faculty for faculty in self.faculties.values() if faculty.name_key == key), None)

    def ensure_subject(self, name: str, code: str = "") -> Subject:
        found = self.find_subject(name, code)
        if found:
            return found
        subject = Subject(str(uuid4()), name.strip(), code.strip())
        self.subjects[subject.subject_id] = subject
        return subject

    def ensure_faculty(self, name: str, email: str = "") -> Faculty:
        found = self.find_faculty(name)
        if found:
            return found
        faculty = Faculty(str(uuid4()), " ".join(name.split()), normalize_name(name), email.strip())
        self.faculties[faculty.faculty_id] = faculty
        return faculty

    def stage_upload(self, upload: TimetableUpload) -> None:
        if upload.upload_id in self.uploads:
            raise ValueError(f"Upload already exists: {upload.upload_id}")
        self.uploads[upload.upload_id] = upload

    def insert_slots(self, slots: list[TimetableSlot]) -> None:
        if any(slot.slot_id in self.slots for slot in slots):
            raise ValueError("A timetable slot id already exists.")
        self.slots.update((slot.slot_id, slot) for slot in slots)

    def commit_upload(self, upload_id: str) -> None:
        upload = self.uploads[upload_id]
        self.uploads[upload_id] = TimetableUpload(**{**asdict(upload), "status": "committed"})

    def discard_upload(self, upload_id: str) -> None:
        self.uploads.pop(upload_id, None)
        self.slots = {key: slot for key, slot in self.slots.items() if slot.upload_id != upload_id}

    def remove_unreferenced_entities(self, subject_ids: set[str], faculty_ids: set[str]) -> None:
        used_subjects = {slot.subject_id for slot in self.slots.values()}
        used_faculty = {slot.faculty_id for slot in self.slots.values() if slot.faculty_id}
        for subject_id in subject_ids - used_subjects:
            self.subjects.pop(subject_id, None)
        for faculty_id in faculty_ids - used_faculty:
            self.faculties.pop(faculty_id, None)


def ensure_indexes(db) -> None:
    """Create the collection indexes required for lookup and unique identities."""
    db.rooms.create_index("room_id", unique=True)
    db.faculty.create_index("faculty_id", unique=True)
    db.faculty.create_index("name_key", unique=True)
    db.subjects.create_index("subject_id", unique=True)
    db.timetable_uploads.create_index("upload_id", unique=True)
    db.timetable_uploads.create_index([("effective_from", 1), ("uploaded_at", -1)])
    db.timetable_slots.create_index("slot_id", unique=True)
    db.timetable_slots.create_index([("upload_id", 1), ("room_id", 1), ("day_of_week", 1)])
    db.schedule_exceptions.create_index("exception_id", unique=True)
    db.schedule_exceptions.create_index([("room_id", 1), ("date", 1)])


class MongoRepository(Repository):
    """MongoDB implementation using pymongo only, without an ODM."""

    def __init__(self, uri: str, db_name: str, client=None) -> None:
        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("MongoRepository requires pymongo; install time-table-interg/requirements.txt.") from exc
        self.client = client or MongoClient(uri, serverSelectionTimeoutMS=3000)
        self.db = self.client[db_name]

    def ensure_indexes(self) -> None:
        ensure_indexes(self.db)

    def get_room(self, room_id: int) -> Room | None:
        doc = self.db.rooms.find_one({"room_id": room_id}, {"_id": 0})
        return Room(**doc) if doc else None

    def save_room(self, room: Room) -> None:
        self.db.rooms.replace_one({"room_id": room.room_id}, asdict(room), upsert=True)

    def list_uploads(self) -> list[TimetableUpload]:
        return [_upload(doc) for doc in self.db.timetable_uploads.find({}, {"_id": 0})]

    def list_subjects(self) -> list[Subject]:
        return [_subject(doc) for doc in self.db.subjects.find({}, {"_id": 0})]

    def list_faculty(self, active_only: bool = True) -> list[Faculty]:
        query = {"active": True} if active_only else {}
        return [_faculty(doc) for doc in self.db.faculty.find(query, {"_id": 0})]

    def list_slots(self, upload_id: str, room_id: int, day_of_week: int) -> list[TimetableSlot]:
        query = {"upload_id": upload_id, "room_id": room_id, "day_of_week": day_of_week}
        return [_slot(doc) for doc in self.db.timetable_slots.find(query, {"_id": 0})]

    def list_exceptions(self, room_id: int, date: str) -> list[ScheduleException]:
        query = {"room_id": room_id, "date": date}
        return [_exception(doc) for doc in self.db.schedule_exceptions.find(query, {"_id": 0})]

    def add_exception(self, exception: ScheduleException) -> None:
        self.db.schedule_exceptions.insert_one(asdict(exception))

    def get_subject(self, subject_id: str) -> Subject | None:
        doc = self.db.subjects.find_one({"subject_id": subject_id}, {"_id": 0})
        return _subject(doc) if doc else None

    def get_faculty(self, faculty_id: str) -> Faculty | None:
        doc = self.db.faculty.find_one({"faculty_id": faculty_id}, {"_id": 0})
        return _faculty(doc) if doc else None

    def faculty_names(self) -> list[str]:
        return [doc["name"] for doc in self.db.faculty.find({"active": True}, {"name": 1, "_id": 0})]

    def find_subject(self, name: str, code: str = "") -> Subject | None:
        query = {"subject_code": code.strip()} if code.strip() else {"subject_name": name.strip()}
        doc = self.db.subjects.find_one(query, {"_id": 0})
        return _subject(doc) if doc else None

    def find_faculty(self, name: str) -> Faculty | None:
        doc = self.db.faculty.find_one({"name_key": normalize_name(name)}, {"_id": 0})
        return _faculty(doc) if doc else None

    def ensure_subject(self, name: str, code: str = "") -> Subject:
        found = self.find_subject(name, code)
        if found:
            return found
        subject = Subject(str(uuid4()), name.strip(), code.strip())
        self.db.subjects.insert_one(asdict(subject))
        return subject

    def ensure_faculty(self, name: str, email: str = "") -> Faculty:
        found = self.find_faculty(name)
        if found:
            return found
        faculty = Faculty(str(uuid4()), " ".join(name.split()), normalize_name(name), email.strip())
        self.db.faculty.insert_one(asdict(faculty))
        return faculty

    def stage_upload(self, upload: TimetableUpload) -> None:
        self.db.timetable_uploads.insert_one(asdict(upload))

    def insert_slots(self, slots: list[TimetableSlot]) -> None:
        if slots:
            self.db.timetable_slots.insert_many([asdict(slot) for slot in slots], ordered=True)

    def commit_upload(self, upload_id: str) -> None:
        result = self.db.timetable_uploads.update_one(
            {"upload_id": upload_id, "status": "staged"}, {"$set": {"status": "committed"}}
        )
        if result.matched_count != 1:
            raise ValueError(f"Staged upload not found: {upload_id}")

    def discard_upload(self, upload_id: str) -> None:
        self.db.timetable_slots.delete_many({"upload_id": upload_id})
        self.db.timetable_uploads.delete_one({"upload_id": upload_id, "status": "staged"})

    def remove_unreferenced_entities(self, subject_ids: set[str], faculty_ids: set[str]) -> None:
        for subject_id in subject_ids:
            if self.db.timetable_slots.count_documents({"subject_id": subject_id}) == 0:
                self.db.subjects.delete_one({"subject_id": subject_id})
        for faculty_id in faculty_ids:
            if self.db.timetable_slots.count_documents({"faculty_id": faculty_id}) == 0:
                self.db.faculty.delete_one({"faculty_id": faculty_id})


def _upload(doc: dict) -> TimetableUpload:
    return TimetableUpload(**doc)


def _slot(doc: dict) -> TimetableSlot:
    return TimetableSlot(**doc)


def _exception(doc: dict) -> ScheduleException:
    return ScheduleException(**doc)


def _subject(doc: dict) -> Subject:
    return Subject(**doc)


def _faculty(doc: dict) -> Faculty:
    return Faculty(**doc)
