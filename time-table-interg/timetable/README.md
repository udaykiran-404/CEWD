# Timetable package

The package resolves schedule facts using the supplied naive local timestamp; it
does not consult the system clock. It supports an in-memory repository for tests
and demos, plus MongoDB persistence through `pymongo`.

Install the package-specific dependencies from the repository root:

```powershell
python -m pip install -r time-table-interg/requirements.txt
```

From `time-table-interg/`, create a template with:

```powershell
python -c "from timetable.importer import create_template; create_template('sample.xlsx')"
```

The M1 acceptance demo imports the workbook into an in-memory repository and
prints the resolved context:

```powershell
py -m timetable.demo --xlsx sample.xlsx --at 2026-09-03T14:30
```

Pass both `--mongo-uri` and `--db-name` to persist and query the upload in
MongoDB. Import previews are available with `import_timetable(..., dry_run=True)`;
validation errors do not write data.

## Schedule-aware decision policy

`decision.DecisionEngine` keeps the existing fixed-timer behavior when
`schedule_ctx` is omitted. With a resolved context, supply the `policy`
configuration and the video-clock timestamp to `step(..., schedule_ctx=ctx,
now=video_time)`. The result includes `situation`, `action`, `reason`,
`required_s`, a responsible-session snapshot, recipient, and a `policy_change`
event when the situation or action changes. Policy timing values are required
from configuration; `in_session.theory.alert_after_s` and
`in_session.lab.alert_after_s` may be `null` to suppress alerts during those
sessions.

The worker enables timetable lookup only when `timetable.enabled` is true.
Unavailable MongoDB or missing timetable data is warned once and falls back to
the fixed timer. Context lookups are cached for `timetable.cache_s`, with cache
refresh at a session boundary. Alert rows keep a JSON session snapshot,
recipient, room ID, and lifecycle status; existing dashboard query methods
remain available.

## Dashboard operations

From `time-table-interg/`, run the dashboard with:

```powershell
streamlit run dashboard.py
```

Configure `timetable.mongo_uri`, `timetable.db_name`, and `timetable.room_id`
in `config.yaml` to enable timetable display and administration. The worker
continues to use fixed-timer behavior until `timetable.enabled` is explicitly
set to `true`. The dashboard previews workbook validation before the explicit
commit action, and provides date-specific holiday, cancellation, modification,
substitution, and extra-session exceptions. Current and next sessions are
resolved against the latest worker record's video-clock timestamp.

## Alert notifications

Set `notifications.enabled: true` and supply SMTP settings plus `sender` to
send an email when a new alert opens. The worker sends to the authorities
configured in `cewd.rooms.authority_emails`. Delivery failures are recorded
without stopping detection. Each alert can be acknowledged from the dashboard;
acknowledgement is persisted in SQLite and changes the alert status from
`PENDING` to `ACKNOWLEDGED`.

Run the focused tests from this directory:

```powershell
py tests/test_timetable.py
py tests/test_timetable_importer.py
py tests/test_decision.py
py tests/test_worker_timetable.py
py tests/test_store.py
```
