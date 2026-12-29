"""Pure occupancy/appliance decision state machine with optional schedule policy."""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime
import logging
from typing import Any


logger = logging.getLogger(__name__)


class DecisionEngine:
    def __init__(
        self, cfg: Mapping[str, Any], tick_s: float = 1.0,
        policy_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        if tick_s <= 0:
            raise ValueError("tick_s must be greater than zero.")
        self.c, self.tick = cfg, tick_s
        self.policy = policy_cfg if policy_cfg is not None else cfg.get("policy")
        n = lambda seconds: max(1, int(round(seconds / tick_s)))
        self.pw = deque(maxlen=n(cfg["person_window_s"]))
        self.lw = deque(maxlen=n(cfg["light_window_s"]))
        self.close_person_n = n(cfg["close_person_s"])
        self.close_off_n = n(cfg["close_off_s"])
        self.light = "UNKNOWN"
        self.candidate_s = self.unknown_s = self.elapsed = 0.0
        self.person_streak = self.off_streak = 0
        self.alert_open, self.reasons = False, []
        self.episode_active = False
        self.episode_started_before_session_end = False
        self.post_session_verify_s = 0.0
        self.responsible_session = None
        self.recipient = None
        self.last_situation = self.last_action = None

    def invalidate_view(self) -> bool:
        """Clear temporal state when camera-view trust is lost; return alert status."""
        was_open = self.alert_open
        self.pw.clear()
        self.lw.clear()
        self.light = "UNKNOWN"
        self.candidate_s = self.unknown_s = self.elapsed = 0.0
        self.person_streak = self.off_streak = 0
        self.alert_open, self.reasons = False, []
        self._reset_episode()
        self.last_situation = self.last_action = None
        return was_open

    def step(
        self, person_count: int | None, light_count: int | None, fan_state: str,
        schedule_ctx: Any = None, now: datetime | None = None,
    ) -> dict[str, Any]:
        """Advance one tick; ``None`` counts represent an unknown vision observation."""
        policy = self._validated_policy() if schedule_ctx is not None else None
        self.elapsed += self.tick
        person_known = person_count is not None
        light_known = light_count is not None
        self.pw.append(1 if person_known and person_count > 0 else 0)
        if light_known:
            self.lw.append(1 if light_count > 0 else 0)

        occupied = sum(self.pw) >= self.c["person_min_hits"]
        hits = sum(self.lw)
        if len(self.lw) == self.lw.maxlen:
            if hits >= self.c["light_on_hits"]:
                self.light = "ON"
            elif hits == 0:
                self.light = "OFF"

        fan = fan_state if fan_state in ("ON", "OFF", "UNKNOWN") else "UNKNOWN"
        light = self.light
        running = fan == "ON" or light == "ON"
        all_off = fan == "OFF" and light == "OFF"
        observation_unknown = not person_known or not light_known
        self.person_streak = self.person_streak + 1 if person_known and person_count > 0 else 0
        self.off_streak = self.off_streak + 1 if all_off else 0

        if self.elapsed <= self.c["warmup_s"]:
            status = "WARMUP"
        elif occupied:
            status, self.candidate_s, self.unknown_s = "NORMAL", 0.0, 0.0
        elif running:
            status, self.unknown_s = "CANDIDATE", 0.0
            self.candidate_s += self.tick
        elif all_off:
            status, self.candidate_s, self.unknown_s = "EMPTY_OFF", 0.0, 0.0
        else:
            status = "UNKNOWN"
            self.unknown_s += self.tick
            if self.unknown_s > self.c["unknown_grace_s"]:
                self.candidate_s = 0.0

        event = close_reason = None
        situation = "NO_SESSION"
        action, reason, required_s = "NONE", "warmup", None
        policy_change = None
        responsible_session = self._copy_responsible()
        recipient = self.recipient

        if schedule_ctx is None:
            if not self.alert_open and status == "CANDIDATE" and self.candidate_s >= self.c["alert_after_s"]:
                if not observation_unknown:
                    event = self._open_alert(fan, light)
                else:
                    self.candidate_s = 0.0
                    status = "UNKNOWN"
            elif self.alert_open:
                close_reason = self._close_reason()
                if close_reason:
                    self._close_alert()
                    event = "close"
            if observation_unknown and not self.alert_open and status == "CANDIDATE":
                self.candidate_s = 0.0
                status = "UNKNOWN"
            if self.alert_open:
                status, action, reason = "ALERT", "ALERT", "fixed_timer_alert"
                required_s = self.c["alert_after_s"]
            elif status == "CANDIDATE":
                action, reason, required_s = "WAIT", "fixed_timer_pending", self.c["alert_after_s"]
            else:
                action, reason = "NONE", self._inactive_reason(status)
            policy_change = self._record_policy_state(situation, action, reason)
        else:
            situation, effective_now = _situation(schedule_ctx, now, policy)
            stale = bool(_get(schedule_ctx, "stale", False) or _get(schedule_ctx, "observation_stale", False))
            if self.elapsed <= self.c["warmup_s"]:
                action, reason = "NONE", "warmup"
                if not self.alert_open:
                    self._reset_episode()
            elif observation_unknown or stale:
                action = "NONE"
                reason = "stale_observation" if stale else "vision_unknown"
                status = "UNKNOWN"
                self.candidate_s = 0.0
                if not self.alert_open:
                    self._reset_episode()
            elif occupied or (person_known and person_count > 0):
                action, reason = "NONE", "room_occupied"
                self.candidate_s = 0.0
                if not self.alert_open:
                    self._reset_episode()
            elif all_off:
                action, reason = "NONE", "appliances_off"
                if not self.alert_open:
                    self._reset_episode()
            elif not running:
                action, reason = "NONE", "appliance_state_unknown"
                self.candidate_s = 0.0
                if not self.alert_open:
                    self._reset_episode()
            else:
                if not self.episode_active:
                    self._start_episode(schedule_ctx, effective_now, situation, policy)
                action, reason, required_s = self._policy_action(
                    situation, schedule_ctx, effective_now, policy,
                )
                if not self.alert_open and action == "ALERT":
                    event = self._open_alert(fan, light)

            if self.alert_open:
                close_reason = self._close_reason()
                if close_reason:
                    self._close_alert()
                    event = "close"
                else:
                    status, action = "ALERT", "ALERT"
                    reason = "alert_open"
                    required_s = self._required_for_situation(situation, schedule_ctx, effective_now, policy)
            elif status == "ALERT":
                status = "CANDIDATE"

            responsible_session = self._copy_responsible()
            recipient = self.recipient
            policy_change = self._record_policy_state(situation, action, reason)

        return {
            "status": status, "occupied": occupied, "light_state": light, "fan_state": fan,
            "candidate_s": self.candidate_s, "event": event, "close_reason": close_reason,
            "reasons": list(self.reasons), "situation": situation, "action": action,
            "reason": reason, "required_s": required_s,
            "responsible_session": responsible_session, "recipient": recipient,
            "policy_change": policy_change,
        }

    def _validated_policy(self) -> Mapping[str, Any]:
        if self.policy is None:
            raise ValueError("policy_cfg is required when schedule_ctx is provided.")
        required = (
            "min_alert_after_s", "post_session_grace_s", "verify_s", "transition_window_s",
            "gap_after_s", "no_session_after_s", "holiday_after_s",
            "responsible_session_lookback_extra_s", "fallback_recipient", "in_session",
        )
        missing = [key for key in required if key not in self.policy]
        if missing:
            raise ValueError(f"Missing policy configuration: {', '.join(missing)}.")
        for key in (
            "min_alert_after_s", "post_session_grace_s", "verify_s", "transition_window_s",
            "gap_after_s", "no_session_after_s", "holiday_after_s",
            "responsible_session_lookback_extra_s",
        ):
            if self.policy[key] < 0:
                raise ValueError(f"policy.{key} must not be negative.")
        if not isinstance(self.policy["in_session"], Mapping):
            raise ValueError("policy.in_session must be a mapping.")
        for kind in ("theory", "lab"):
            session_policy = self.policy["in_session"].get(kind)
            if not isinstance(session_policy, Mapping) or "alert_after_s" not in session_policy:
                raise ValueError(f"policy.in_session.{kind}.alert_after_s is required.")
        return self.policy

    def _policy_action(
        self, situation: str, context: Any, now: datetime | None,
        policy: Mapping[str, Any],
    ) -> tuple[str, str, float | None]:
        if situation == "TRANSITION":
            self.post_session_verify_s = 0.0
            return "WAIT", "transition_suppressed", None
        if situation == "IN_SESSION":
            self.post_session_verify_s = 0.0
            current = _get(context, "current")
            kind = str(_get(current, "session_type", "")).casefold()
            session_policy = policy["in_session"].get(kind, {})
            configured = session_policy.get("alert_after_s")
            if configured is None:
                return "WAIT", "in_session_alert_disabled", None
            required_s = self._floor(configured, policy)
            return self._threshold_action(required_s, "in_session_threshold")
        if situation == "JUST_ENDED":
            self.post_session_verify_s = 0.0
            return "WAIT", "post_session_grace", self._floor(policy["verify_s"], policy)

        if situation == "GAP" and self.episode_started_before_session_end:
            age_s = _seconds_since_previous_end(context, now)
            if age_s is not None and age_s > policy["post_session_grace_s"]:
                self.post_session_verify_s += self.tick
                required_s = self._floor(policy["verify_s"], policy)
                if self.post_session_verify_s >= required_s:
                    return "ALERT", "post_session_verified", required_s
                return "VERIFY", "post_session_verification", required_s
            self.post_session_verify_s = 0.0
            return "WAIT", "post_session_grace", policy["verify_s"]

        self.post_session_verify_s = 0.0
        key = {
            "HOLIDAY": "holiday_after_s",
            "NO_SESSION": "no_session_after_s",
            "GAP": "gap_after_s",
        }.get(situation)
        if key is None:
            return "WAIT", "policy_wait", None
        required_s = self._floor(policy[key], policy)
        return self._threshold_action(required_s, f"{situation.lower()}_threshold")

    def _threshold_action(self, required_s: float, reason: str) -> tuple[str, str, float]:
        if self.candidate_s >= required_s:
            return "ALERT", reason.replace("_threshold", "_eligible"), required_s
        return "WAIT", f"{reason}_pending", required_s

    @staticmethod
    def _floor(seconds: float, policy: Mapping[str, Any]) -> float:
        return max(float(seconds), float(policy["min_alert_after_s"]))

    def _required_for_situation(
        self, situation: str, context: Any, now: datetime | None,
        policy: Mapping[str, Any],
    ) -> float | None:
        if situation == "IN_SESSION":
            current = _get(context, "current")
            kind = str(_get(current, "session_type", "")).casefold()
            configured = policy["in_session"].get(kind, {}).get("alert_after_s")
            return self._floor(configured, policy) if configured is not None else None
        if situation == "TRANSITION":
            return None
        if situation == "GAP" and self.episode_started_before_session_end:
            age_s = _seconds_since_previous_end(context, now)
            if age_s is not None and age_s > policy["post_session_grace_s"]:
                return self._floor(policy["verify_s"], policy)
        key = {
            "HOLIDAY": "holiday_after_s",
            "NO_SESSION": "no_session_after_s",
            "GAP": "gap_after_s",
        }.get(situation)
        if key:
            return self._floor(policy[key], policy)
        if situation == "JUST_ENDED":
            return self._floor(policy["verify_s"], policy)
        return None

    def _start_episode(
        self, context: Any, now: datetime | None, situation: str,
        policy: Mapping[str, Any],
    ) -> None:
        self.episode_active = True
        age_s = _seconds_since_previous_end(context, now)
        self.episode_started_before_session_end = (
            situation in ("IN_SESSION", "JUST_ENDED")
            or (age_s is not None and age_s <= policy["post_session_grace_s"])
        )
        self.post_session_verify_s = 0.0
        self.responsible_session = _responsible_session(context, now, policy)
        self.recipient = (
            self.responsible_session.get("faculty_email")
            if self.responsible_session else None
        ) or policy["fallback_recipient"]

    def _reset_episode(self) -> None:
        self.episode_active = False
        self.episode_started_before_session_end = False
        self.post_session_verify_s = 0.0
        self.responsible_session = None
        self.recipient = None

    def _copy_responsible(self) -> dict[str, Any] | None:
        return deepcopy(self.responsible_session) if self.responsible_session else None

    def _open_alert(self, fan: str, light: str) -> str:
        self.alert_open = True
        self.reasons = [
            name for name, active in (("fan", fan == "ON"), ("light", light == "ON")) if active
        ]
        return "open"

    def _close_reason(self) -> str | None:
        if self.person_streak >= self.close_person_n:
            return "person_arrived"
        if self.off_streak >= self.close_off_n:
            return "appliances_off"
        return None

    def _close_alert(self) -> None:
        self.alert_open = False
        self.candidate_s = 0.0
        self._reset_episode()

    def _record_policy_state(
        self, situation: str, action: str, reason: str,
    ) -> dict[str, str | None] | None:
        changed = situation != self.last_situation or action != self.last_action
        change = None
        if changed:
            change = {
                "from_situation": self.last_situation,
                "to_situation": situation,
                "from_action": self.last_action,
                "to_action": action,
                "reason": reason,
            }
            logger.info(
                "Policy state changed: situation %s -> %s; action %s -> %s; reason=%s",
                self.last_situation, situation, self.last_action, action, reason,
            )
        self.last_situation, self.last_action = situation, action
        return change

    @staticmethod
    def _inactive_reason(status: str) -> str:
        return {
            "WARMUP": "warmup",
            "NORMAL": "room_occupied",
            "EMPTY_OFF": "appliances_off",
            "UNKNOWN": "appliance_state_unknown",
        }.get(status, "no_candidate")


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _seconds_since_previous_end(context: Any, now: datetime | None) -> float | None:
    previous = _get(context, "previous")
    ended = _get(previous, "end")
    if isinstance(now, datetime) and isinstance(ended, datetime):
        return (now - ended).total_seconds()
    minutes = _get(context, "minutes_since_previous_end")
    if minutes is not None:
        return float(minutes) * 60.0
    return None


def _seconds_until_next_start(context: Any, now: datetime | None) -> float | None:
    next_session = _get(context, "next")
    starts = _get(next_session, "start")
    if isinstance(now, datetime) and isinstance(starts, datetime):
        return (starts - now).total_seconds()
    minutes = _get(context, "minutes_until_next_start")
    return float(minutes) * 60.0 if minutes is not None else None


def _situation(
    context: Any, now_override: datetime | None, policy: Mapping[str, Any],
) -> tuple[str, datetime | None]:
    now = now_override or _get(context, "now")
    if now is not None and not isinstance(now, datetime):
        raise ValueError("DecisionEngine expects a naive local datetime.")
    if now is not None and now.tzinfo is not None:
        raise ValueError("DecisionEngine expects a naive local datetime.")
    if _get(context, "is_holiday", False):
        return "HOLIDAY", now
    source = _get(context, "source", "none")
    if source == "none":
        return "NO_SESSION", now

    if now is None:
        raise ValueError("A naive local now value is required with schedule_ctx.")

    current = _get(context, "current")
    if current is not None and str(_get(current, "session_type", "")).upper() != "BREAK":
        return "IN_SESSION", now

    if current is None:
        until_s = _seconds_until_next_start(context, now)
        if until_s is not None and until_s <= policy["transition_window_s"]:
            return "TRANSITION", now
        since = _seconds_since_previous_end(context, now)
        if since is not None and 0 <= since < policy["post_session_grace_s"]:
            return "JUST_ENDED", now
    return "GAP", now


def _responsible_session(
    context: Any, now: datetime | None, policy: Mapping[str, Any],
) -> dict[str, Any] | None:
    current = _get(context, "current")
    if current is not None and str(_get(current, "session_type", "")).upper() != "BREAK":
        return _session_snapshot(current)

    previous = _get(context, "previous")
    age = _seconds_since_previous_end(context, now)
    lookback_s = (
        policy["post_session_grace_s"] + policy["verify_s"]
        + policy["responsible_session_lookback_extra_s"]
    )
    if previous is not None and age is not None and 0 <= age <= lookback_s:
        return _session_snapshot(previous)
    return None


def _session_snapshot(session: Any) -> dict[str, Any]:
    to_dict = getattr(session, "to_dict", None)
    if callable(to_dict):
        return deepcopy(to_dict())
    if isinstance(session, Mapping):
        return deepcopy(dict(session))
    fields = (
        "slot_id", "subject", "subject_code", "faculty_id", "faculty_name",
        "faculty_email", "session_type", "start", "end", "is_exception",
        "exception_type",
    )
    snapshot = {}
    for field in fields:
        value = _get(session, field)
        snapshot[field] = value.isoformat() if isinstance(value, datetime) else value
    return snapshot
