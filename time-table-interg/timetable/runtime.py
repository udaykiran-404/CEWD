"""Worker-side timetable setup and once-only fallback warnings."""

import logging
from datetime import datetime
from typing import Any, Callable

from .repository import MongoRepository
from .service import TimetableService


class TimetableRuntime:
    """Keep schedule failures at the integration boundary and preserve fixed-timer fallback."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        repository_factory: Callable = MongoRepository,
        service_factory: Callable = TimetableService,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.service = None
        self._warned = False
        if not config.get("enabled", False):
            return
        try:
            uri = config.get("mongo_uri")
            db_name = config.get("db_name")
            if not uri or not db_name:
                raise ValueError("timetable.mongo_uri and timetable.db_name are required when enabled.")
            repository = repository_factory(uri, db_name)
            repository.ensure_indexes()
            self.service = service_factory(
                repository,
                room_id=int(config.get("room_id", 1)),
                cache_s=float(config.get("cache_s", 30)),
            )
        except Exception as exc:
            self._warn_fallback(
                f"timetable setup failed ({type(exc).__name__}); fixed-timer fallback is active."
            )

    def get_context(self, now: datetime):
        if self.service is None:
            return None
        try:
            context = self.service.get_context(now)
            if context.source == "none":
                self._warn_fallback("no timetable data is available; using fixed-timer monitoring.")
                return None
        except Exception as exc:
            self.service = None
            self._warn_fallback(
                f"timetable lookup failed ({type(exc).__name__}); fixed-timer fallback is active."
            )
            return None
        return context

    def get_authority_recipients(self) -> list[str]:
        if self.service is None:
            return []
        try:
            room = self.service.repository.get_room(self.service.room_id)
            if room is None:
                return []
            return [
                str(email).strip()
                for email in (room.authority_emails or [])
                if str(email).strip()
            ]
        except Exception as exc:
            self.logger.warning("Could not load authority recipients: %s", exc)
            return []

    def _warn_fallback(self, message: str) -> None:
        if not self._warned:
            self.logger.warning("%s", message)
            self._warned = True
