"""Alert notification delivery."""

from email.message import EmailMessage
import smtplib
import os
from typing import Any, Mapping


class NotificationError(RuntimeError):
    pass


class AlertNotifier:
    def __init__(self, cfg: Mapping[str, Any] | None = None) -> None:
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled"))

    def recipient_for(self, recipient: str | None) -> str | None:
        if not recipient:
            return None
        recipients = [
            item.strip()
            for item in recipient.split(",")
            if item and item.strip()
        ]
        return ", ".join(recipients) or None

    def send_alert(
        self, alert_id: int, room: str, start_ts: str, recipient: str | None,
        reasons: list[str], responsible_session: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return False, "disabled"
        recipient = self.recipient_for(recipient)
        if not recipient:
            return False, "no recipient"
        host = os.path.expandvars(str(self.cfg.get("smtp_host") or ""))
        sender = os.path.expandvars(str(self.cfg.get("sender") or ""))
        if not host or not sender:
            return False, "SMTP host and sender are required"

        message = EmailMessage()
        message["Subject"] = f"CEWD alert #{alert_id}: possible energy waste in {room}"
        message["From"] = sender
        message["To"] = recipient
        body = [
            f"CEWD detected possible energy waste in {room}.",
            f"Alert #{alert_id} opened at {start_ts}.",
            f"Appliances: {', '.join(reasons) or 'unknown'}",
        ]
        if responsible_session:
            subject = responsible_session.get("subject") or "Unknown subject"
            faculty = responsible_session.get("faculty_name") or "Unassigned"
            body.append(f"Responsible session: {subject}; faculty: {faculty}")
        message.set_content("\n".join(body))

        try:
            port = int(os.path.expandvars(str(self.cfg.get("smtp_port", 587))))
            timeout = float(self.cfg.get("timeout_s", 10))
            if self.cfg.get("use_ssl"):
                client = smtplib.SMTP_SSL(host, port, timeout=timeout)
            else:
                client = smtplib.SMTP(host, port, timeout=timeout)
            with client:
                if not self.cfg.get("use_ssl") and self.cfg.get("use_tls", True):
                    client.starttls()
                username = os.path.expandvars(str(self.cfg.get("username") or ""))
                password = os.path.expandvars(str(self.cfg.get("password") or ""))
                if username:
                    client.login(username, password or "")
                client.send_message(message)
        except (OSError, smtplib.SMTPException, ValueError) as exc:
            raise NotificationError(f"could not send alert #{alert_id}: {exc}") from exc
        return True, None
