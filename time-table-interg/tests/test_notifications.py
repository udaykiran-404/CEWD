"""Alert email notification tests."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from notifications import AlertNotifier


def test_disabled_notification_is_skipped():
    notifier = AlertNotifier({"enabled": False})
    sent, reason = notifier.send_alert(
        1, "C-18", "2026-09-03T14:00:00", "a@example.test", ["fan"],
    )
    assert not sent and reason == "disabled"


def test_recipient_for_preserves_attributed_recipient():
    notifier = AlertNotifier({"enabled": True})
    assert notifier.recipient_for("faculty@example.test") == "faculty@example.test"


def test_missing_recipient_is_skipped():
    notifier = AlertNotifier({
        "enabled": True, "smtp_host": "smtp.example.test",
        "sender": "cewd@example.test",
    })
    sent, reason = notifier.send_alert(
        1, "C-18", "2026-09-03T14:00:00", None, ["fan"],
    )
    assert not sent and reason == "no recipient"


def test_smtp_delivery_builds_and_sends_alert_message():
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent["connection"] = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            sent["tls"] = True

        def send_message(self, message):
            sent["message"] = message

    with patch("notifications.smtplib.SMTP", FakeSMTP):
        notifier = AlertNotifier({
            "enabled": True,
            "smtp_host": "smtp.example.test",
            "smtp_port": 2525,
            "sender": "cewd@example.test",
            "use_tls": True,
        })
        ok, reason = notifier.send_alert(
            7, "C-18", "2026-09-03T14:00:00", "faculty@example.test", ["fan"],
            {"subject": "Mathematics", "faculty_name": "Dr Ada"},
        )
    assert ok and reason is None
    assert sent["connection"] == ("smtp.example.test", 2525, 10.0)
    assert sent["tls"]
    assert sent["message"]["To"] == "faculty@example.test"
    assert "#7" in sent["message"]["Subject"]
    assert "Mathematics" in sent["message"].get_content()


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
