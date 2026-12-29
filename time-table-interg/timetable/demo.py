"""Print the resolved timetable context from a validated timetable workbook."""

import argparse
import json
from datetime import datetime

import yaml

from .importer import import_timetable
from .repository import InMemoryRepository, MongoRepository, Repository
from .service import TimetableService


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", required=True)
    parser.add_argument("--at", required=True, help="Local date/time in ISO format")
    parser.add_argument("--config")
    parser.add_argument("--mongo-uri")
    parser.add_argument("--db-name")
    parser.add_argument("--room-id", type=int, default=1)
    args = parser.parse_args()

    timetable_config = {}
    if args.config:
        with open(args.config, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        timetable_config = config.get("timetable") or {}
    uri = args.mongo_uri or timetable_config.get("mongo_uri")
    db_name = args.db_name or timetable_config.get("db_name")
    if bool(uri) != bool(db_name):
        parser.error("Provide both --mongo-uri and --db-name, or neither.")
    repository: Repository = MongoRepository(uri, db_name) if uri else InMemoryRepository()
    if isinstance(repository, MongoRepository):
        repository.ensure_indexes()
    room_id = int(timetable_config.get("room_id", args.room_id))
    now = datetime.fromisoformat(args.at)
    result = import_timetable(
        args.xlsx, repository, uploaded_at=now.isoformat(),
        effective_from=now.date().isoformat(), uploaded_by="demo", room_id=room_id,
    )
    if result["errors"]:
        print(json.dumps({"errors": result["errors"], "warnings": result["warnings"]}, indent=2))
        raise SystemExit(1)
    context = TimetableService(repository, room_id).get_context(now)
    print(json.dumps(context.to_dict(), indent=2))


if __name__ == "__main__":
    main()
