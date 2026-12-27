"""Decision engine: smoothing of the three signals + alert state machine.
Pure logic (no video, no model), so it can be unit-tested.

Inputs per tick:  person_count (YOLO), light_count (YOLO), fan_state (fan_motion: ON/OFF/UNKNOWN)
Statuses:         WARMUP, NORMAL (occupied), EMPTY_OFF, CANDIDATE (empty + running),
                  ALERT, UNKNOWN (inputs not known; never raises an alert)
"""
from collections import deque


class DecisionEngine:
    def __init__(self, cfg, tick_s=1.0):
        self.c, self.tick = cfg, tick_s
        n = lambda s: max(1, int(round(s / tick_s)))
        self.pw = deque(maxlen=n(cfg["person_window_s"]))
        self.lw = deque(maxlen=n(cfg["light_window_s"]))
        self.close_person_n = n(cfg["close_person_s"])
        self.close_off_n = n(cfg["close_off_s"])
        self.light = "UNKNOWN"
        self.candidate_s = self.unknown_s = self.elapsed = 0.0
        self.person_streak = self.off_streak = 0
        self.alert_open, self.reasons = False, []

    def invalidate_view(self):
        """Clear temporal state when camera-view trust is lost; return alert status."""
        was_open = self.alert_open
        self.pw.clear()
        self.lw.clear()
        self.light = "UNKNOWN"
        self.candidate_s = self.unknown_s = self.elapsed = 0.0
        self.person_streak = self.off_streak = 0
        self.alert_open, self.reasons = False, []
        return was_open

    def step(self, person_count, light_count, fan_state):
        c = self.c
        self.elapsed += self.tick
        self.pw.append(1 if person_count > 0 else 0)
        self.lw.append(1 if light_count > 0 else 0)
        occupied = sum(self.pw) >= c["person_min_hits"]

        hits = sum(self.lw)                       # light: ON if seen often, OFF if never, else keep
        if len(self.lw) == self.lw.maxlen:
            if hits >= c["light_on_hits"]:
                self.light = "ON"
            elif hits == 0:
                self.light = "OFF"
        light, fan = self.light, fan_state

        running = fan == "ON" or light == "ON"
        all_off = fan == "OFF" and light == "OFF"
        # closing uses RAW consecutive person detections, so one stray detection cannot close an alert
        self.person_streak = self.person_streak + 1 if person_count > 0 else 0
        self.off_streak = self.off_streak + 1 if all_off else 0

        if self.elapsed <= c["warmup_s"]:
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
            if self.unknown_s > c["unknown_grace_s"]:
                self.candidate_s = 0.0

        event = close_reason = None
        if not self.alert_open:
            if status == "CANDIDATE" and self.candidate_s >= c["alert_after_s"]:
                self.alert_open, event = True, "open"
                self.reasons = [n for n, on in (("fan", fan == "ON"), ("light", light == "ON")) if on]
        else:
            if self.person_streak >= self.close_person_n:
                close_reason = "person_arrived"
            elif self.off_streak >= self.close_off_n:
                close_reason = "appliances_off"
            if close_reason:
                self.alert_open, event, self.candidate_s = False, "close", 0.0
        if self.alert_open:
            status = "ALERT"

        return {"status": status, "occupied": occupied, "light_state": light, "fan_state": fan,
                "candidate_s": self.candidate_s, "event": event, "close_reason": close_reason,
                "reasons": list(self.reasons)}
