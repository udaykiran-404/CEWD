"""Worker timetable fallback tests; no MongoDB or video is required."""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from timetable.runtime import TimetableRuntime


class CapturingLogger:
    def __init__(self):
        self.messages = []

    def warning(self, message, *args):
        self.messages.append(message % args)


class FakeContext:
    def __init__(self, source):
        self.source = source


class FakeRepository:
    def __init__(self, uri, db_name, fail=False):
        self.fail = fail
        self.indexes_ready = False

    def ensure_indexes(self):
        if self.fail:
            raise ConnectionError("MongoDB unavailable")
        self.indexes_ready = True


class FakeService:
    def __init__(self, repository, room_id, cache_s, result=None, fail=False):
        self.repository = repository
        self.room_id = room_id
        self.cache_s = cache_s
        self.result = result
        self.fail = fail

    def get_context(self, now):
        if self.fail:
            raise ConnectionError("schedule read failed")
        return self.result


def test_disabled_timetable_keeps_fixed_timer_fallback_without_warning():
    logger = CapturingLogger()
    runtime = TimetableRuntime({"enabled": False}, logger=logger)
    assert runtime.get_context(datetime(2026, 9, 3, 14)) is None
    assert logger.messages == []


def test_missing_schedule_warns_once_and_returns_no_context():
    logger = CapturingLogger()
    runtime = TimetableRuntime(
        {"enabled": True, "mongo_uri": "mongodb://unused", "db_name": "test"},
        repository_factory=FakeRepository,
        service_factory=lambda repository, room_id, cache_s: FakeService(
            repository, room_id, cache_s, FakeContext("none"),
        ),
        logger=logger,
    )
    now = datetime(2026, 9, 3, 14)
    assert runtime.get_context(now) is None
    assert runtime.get_context(now) is None
    assert len(logger.messages) == 1


def test_service_setup_failure_is_logged_and_does_not_escape():
    logger = CapturingLogger()
    runtime = TimetableRuntime(
        {"enabled": True, "mongo_uri": "mongodb://unused", "db_name": "test"},
        repository_factory=lambda uri, db: FakeRepository(uri, db, fail=True),
        logger=logger,
    )
    assert runtime.get_context(datetime(2026, 9, 3, 14)) is None
    assert len(logger.messages) == 1 and "setup failed" in logger.messages[0]


def test_lookup_failure_disables_service_and_logs_once():
    logger = CapturingLogger()
    runtime = TimetableRuntime(
        {"enabled": True, "mongo_uri": "mongodb://unused", "db_name": "test"},
        repository_factory=FakeRepository,
        service_factory=lambda repository, room_id, cache_s: FakeService(
            repository, room_id, cache_s, fail=True,
        ),
        logger=logger,
    )
    now = datetime(2026, 9, 3, 14)
    assert runtime.get_context(now) is None
    assert runtime.get_context(now) is None
    assert len(logger.messages) == 1 and "lookup failed" in logger.messages[0]


def test_active_context_is_passed_through():
    logger = CapturingLogger()
    expected = FakeContext("timetable")
    runtime = TimetableRuntime(
        {"enabled": True, "mongo_uri": "mongodb://unused", "db_name": "test", "room_id": 7, "cache_s": 12},
        repository_factory=FakeRepository,
        service_factory=lambda repository, room_id, cache_s: FakeService(
            repository, room_id, cache_s, result=expected,
        ),
        logger=logger,
    )
    assert runtime.service.room_id == 7 and runtime.service.cache_s == 12
    assert runtime.get_context(datetime(2026, 9, 3, 14)) is expected
    assert logger.messages == []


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
