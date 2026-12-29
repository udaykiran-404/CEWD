"""Decision policy simulations. Run from time-table-interg with: py tests/test_decision.py"""
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from decision import DecisionEngine
from timetable.models import ScheduleContext, Session


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECISION_CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))["decision"]
POLICY_CFG = {
    "min_alert_after_s": 2,
    "post_session_grace_s": 3,
    "verify_s": 2,
    "transition_window_s": 3,
    "gap_after_s": 5,
    "no_session_after_s": 5,
    "holiday_after_s": 5,
    "responsible_session_lookback_extra_s": 1800,
    "fallback_recipient": "energy@example.test",
    "in_session": {
        "theory": {"alert_after_s": None},
        "lab": {"alert_after_s": None},
    },
}


def engine(policy=None, decision=None):
    cfg = dict(
        DECISION_CFG,
        warmup_s=0,
        person_window_s=1,
        person_min_hits=1,
        light_window_s=1,
        light_on_hits=1,
        alert_after_s=4,
        close_person_s=3,
        close_off_s=2,
    )
    cfg.update(decision or {})
    return DecisionEngine(cfg, tick_s=1, policy_cfg=policy or dict(POLICY_CFG))


def session(kind, start, end, subject="Mathematics", faculty="Dr Ada", email="ada@example.test"):
    return Session(
        slot_id=f"{kind}-slot", subject=subject, subject_code="MATH", faculty_id="faculty-1",
        faculty_name=faculty, faculty_email=email, session_type=kind.upper(),
        start=start, end=end, is_exception=False, exception_type=None,
    )


def context(now, *, current=None, previous=None, next_session=None, source="timetable", holiday=False):
    since = (now - previous.end).total_seconds() / 60 if previous else None
    until = (next_session.start - now).total_seconds() / 60 if next_session else None
    return ScheduleContext(now, holiday, current, previous, next_session, since, until, source)


def run_tick(eng, now, ctx, person=0, light=0, fan="ON"):
    return eng.step(person, light, fan, schedule_ctx=ctx, now=now)


def events(outputs):
    return [output["event"] for output in outputs if output["event"]]


def run_legacy(sequence, **overrides):
    cfg = dict(DECISION_CFG, **overrides)
    eng = DecisionEngine(cfg, tick_s=1)
    return [eng.step(person, light, fan) for person, light, fan in sequence]


def test_legacy_occupied_never_alerts():
    out = run_legacy([(2, 1, "ON")] * 400)
    assert events(out) == [] and out[-1]["status"] == "NORMAL"


def test_legacy_alert_opens_and_closes_after_person_returns():
    sequence = [(1, 0, "ON")] * 30 + [(0, 1, "ON")] * 200 + [(1, 1, "ON")] * 20
    out = run_legacy(sequence, alert_after_s=60)
    opened = next(index for index, item in enumerate(out) if item["event"] == "open")
    closed = next(index for index, item in enumerate(out) if item["event"] == "close")
    assert events(out) == ["open", "close"]
    assert 30 + 5 + 55 <= opened <= 30 + 5 + 65
    assert closed <= 230 + 5 and out[closed]["close_reason"] == "person_arrived"
    assert out[opened]["reasons"] == ["fan", "light"]


def test_legacy_bag_flicker_suppresses_alert():
    sequence = [(1 if index % 3 == 0 else 0, 1, "ON") for index in range(300)]
    assert events(run_legacy(sequence, alert_after_s=60)) == []


def test_legacy_unknown_fan_never_alerts():
    out = run_legacy([(0, 0, "UNKNOWN")] * 600, alert_after_s=60)
    assert events(out) == [] and out[-1]["status"] == "UNKNOWN"


def test_legacy_alert_closes_after_all_appliances_turn_off():
    sequence = [(0, 1, "ON")] * 100 + [(0, 0, "OFF")] * 60
    out = run_legacy(sequence, alert_after_s=40)
    assert events(out) == ["open", "close"]
    closed = next(item for item in out if item["event"] == "close")
    assert closed["close_reason"] == "appliances_off"


def test_legacy_person_blip_does_not_close_alert():
    sequence = [(0, 1, "ON")] * 80 + [(1, 1, "ON")] + [(0, 1, "ON")] * 40
    assert events(run_legacy(sequence, alert_after_s=40)) == ["open"]


def test_legacy_three_person_ticks_close_alert():
    sequence = [(0, 1, "ON")] * 80 + [(1, 1, "ON")] * 3 + [(0, 1, "ON")] * 5
    out = run_legacy(sequence, alert_after_s=40)
    assert events(out) == ["open", "close"]


def test_legacy_warmup_and_view_invalidation():
    warm = run_legacy([(0, 1, "ON")] * 8, alert_after_s=1, warmup_s=10)
    assert events(warm) == [] and warm[-1]["status"] == "WARMUP"
    eng = DecisionEngine(dict(DECISION_CFG, alert_after_s=1), tick_s=1)
    out = [eng.step(0, 1, "ON") for _ in range(20)]
    assert out[-1]["status"] == "ALERT"
    assert eng.invalidate_view() is True and eng.invalidate_view() is False
    after = eng.step(0, 0, "UNKNOWN")
    assert after["status"] == "WARMUP" and after["event"] is None


def test_A_empty_theory_class_does_not_alert_by_default():
    eng = engine()
    start = datetime(2026, 9, 3, 14)
    class_session = session("THEORY", start, start + timedelta(hours=1))
    out = [
        run_tick(eng, start + timedelta(seconds=i), context(start + timedelta(seconds=i), current=class_session))
        for i in range(600)
    ]
    assert events(out) == []
    assert out[-1]["situation"] == "IN_SESSION"
    assert out[-1]["action"] == "WAIT" and out[-1]["reason"] == "in_session_alert_disabled"


def test_B_lab_end_waits_grace_then_verification_and_attributes_lab():
    eng = engine()
    end = datetime(2026, 9, 3, 10)
    lab = session("LAB", end - timedelta(hours=1), end, "Physics", "Dr Grace", "grace@example.test")
    out = []
    for i in range(8):
        now = end + timedelta(seconds=i)
        out.append(run_tick(eng, now, context(now, previous=lab)))
    assert events(out) == ["open"]
    assert next(i for i, item in enumerate(out) if item["event"] == "open") == 5
    assert out[4]["action"] == "VERIFY"
    assert out[5]["responsible_session"]["subject"] == "Physics"
    assert out[5]["responsible_session"]["faculty_name"] == "Dr Grace"
    assert out[5]["recipient"] == "grace@example.test"


def test_C_early_departure_does_not_alert_inside_default_session():
    eng = engine()
    start = datetime(2026, 9, 3, 14)
    class_session = session("THEORY", start, start + timedelta(hours=1))
    out = [
        run_tick(eng, start + timedelta(seconds=i), context(start + timedelta(seconds=i), current=class_session))
        for i in range(900)
    ]
    assert events(out) == []
    assert all(item["situation"] == "IN_SESSION" for item in out)


def test_D_consecutive_sessions_suppress_transition():
    eng = engine(policy=dict(POLICY_CFG, post_session_grace_s=0))
    start = datetime(2026, 9, 3, 10)
    earlier = session("LAB", start - timedelta(hours=1), start)
    later = session("THEORY", start + timedelta(seconds=2), start + timedelta(hours=1))
    out = []
    for i in range(12):
        now = start + timedelta(seconds=i)
        if now < later.start:
            ctx = context(now, previous=earlier, next_session=later)
        else:
            ctx = context(now, current=later, previous=earlier)
        out.append(run_tick(eng, now, ctx))
    assert events(out) == []
    transition = [item for item in out if item["situation"] == "TRANSITION"]
    assert transition and all(item["action"] == "WAIT" for item in transition)
    assert any(item["policy_change"]["reason"] == "transition_suppressed" for item in transition if item["policy_change"])


def test_E_long_gap_after_lab_uses_gap_threshold():
    eng = engine()
    now0 = datetime(2026, 9, 3, 13)
    lab = session("LAB", now0 - timedelta(hours=2), now0 - timedelta(minutes=10), "Physics", "Dr Grace")
    out = []
    for i in range(7):
        now = now0 + timedelta(seconds=i)
        out.append(run_tick(eng, now, context(now, previous=lab)))
    assert events(out) == ["open"]
    assert out[-1]["situation"] == "GAP"
    assert out[-1]["responsible_session"]["subject"] == "Physics"


def test_holiday_and_break_use_configured_timers():
    holiday_engine = engine(policy=dict(POLICY_CFG, holiday_after_s=3))
    now = datetime(2026, 9, 3, 14)
    holiday_out = [
        run_tick(
            holiday_engine, now + timedelta(seconds=i),
            context(now + timedelta(seconds=i), holiday=True),
        )
        for i in range(5)
    ]
    assert events(holiday_out) == ["open"]
    assert holiday_out[-1]["situation"] == "HOLIDAY"

    break_engine = engine(policy=dict(POLICY_CFG, gap_after_s=3))
    break_session = session("BREAK", now, now + timedelta(minutes=15))
    break_out = [
        run_tick(
            break_engine, now + timedelta(seconds=i),
            context(now + timedelta(seconds=i), current=break_session),
        )
        for i in range(5)
    ]
    assert events(break_out) == ["open"]
    assert break_out[-1]["situation"] == "GAP"


def test_F_unknown_camera_stale_observation_and_unknown_fan_do_not_alert():
    eng = engine()
    now = datetime(2026, 9, 3, 14)
    no_schedule = context(now, source="none")
    unknown_camera = run_tick(eng, now, no_schedule, person=None, light=1, fan="ON")
    assert unknown_camera["event"] is None and unknown_camera["action"] == "NONE"

    stale_context = {
        "now": now + timedelta(seconds=1), "source": "none", "is_holiday": False,
        "current": None, "previous": None, "next": None, "stale": True,
    }
    stale = run_tick(eng, now + timedelta(seconds=1), stale_context, light=1, fan="ON")
    assert stale["event"] is None and stale["reason"] == "stale_observation"

    for i in range(20):
        at = now + timedelta(seconds=i + 2)
        result = run_tick(eng, at, context(at, source="none"), light=0, fan="UNKNOWN")
        assert result["event"] is None

    legacy = engine(policy=dict(POLICY_CFG), decision={"alert_after_s": 1})
    outputs = [legacy.step(None, 1, "ON") for _ in range(10)]
    assert events(outputs) == [] and outputs[-1]["status"] == "UNKNOWN"


def test_unknown_observation_does_not_erase_open_alert_attribution():
    policy = dict(POLICY_CFG)
    policy["in_session"] = {
        "theory": {"alert_after_s": 2},
        "lab": {"alert_after_s": 2},
    }
    eng = engine(policy=policy)
    start = datetime(2026, 9, 3, 14)
    lab = session("LAB", start, start + timedelta(hours=1))
    for i in range(2):
        now = start + timedelta(seconds=i)
        out = run_tick(eng, now, context(now, current=lab))
    assert out["event"] == "open"

    now = start + timedelta(seconds=2)
    out = eng.step(None, 1, "ON", schedule_ctx=context(now, current=lab), now=now)
    assert out["status"] == "ALERT"
    assert out["responsible_session"]["faculty_name"] == "Dr Ada"


def test_episode_opens_once_and_reopens_only_after_a_new_episode():
    cfg = dict(POLICY_CFG, gap_after_s=3)
    eng = engine(policy=cfg)
    now = datetime(2026, 9, 3, 14)
    out = []
    for i in range(8):
        at = now + timedelta(seconds=i)
        out.append(run_tick(eng, at, context(at, source="none")))
    for i in range(3):
        at = now + timedelta(seconds=8 + i)
        out.append(run_tick(eng, at, context(at, source="none"), person=1))
    for i in range(8):
        at = now + timedelta(seconds=11 + i)
        out.append(run_tick(eng, at, context(at, source="none")))
    assert events(out) == ["open", "close", "open"]
    assert out[2]["recipient"] == "energy@example.test"


def test_minimum_alert_floor_and_responsible_snapshot_are_enforced():
    cfg = dict(POLICY_CFG, min_alert_after_s=5, gap_after_s=1)
    cfg["in_session"] = {
        "theory": {"alert_after_s": 1},
        "lab": {"alert_after_s": 1},
    }
    eng = engine(policy=cfg)
    now = datetime(2026, 9, 3, 14)
    class_session = session("LAB", now - timedelta(minutes=30), now + timedelta(hours=1))
    first = run_tick(eng, now, context(now, current=class_session))
    assert first["required_s"] == 5
    assert first["responsible_session"]["subject"] == "Mathematics"
    first["responsible_session"]["subject"] = "mutated copy"
    for i in range(1, 4):
        at = now + timedelta(seconds=i)
        result = run_tick(eng, at, context(at, current=class_session))
        assert result["event"] is None
        assert result["responsible_session"]["subject"] == "Mathematics"
    at = now + timedelta(seconds=4)
    result = run_tick(eng, at, context(at, current=class_session))
    assert result["event"] == "open"


def test_fan_coasting_and_legacy_no_schedule_fallback_are_unchanged():
    legacy = engine(policy=dict(POLICY_CFG), decision={"alert_after_s": 120})
    coast = [legacy.step(0, 0, "ON") for _ in range(80)]
    coast.extend(legacy.step(0, 0, "OFF") for _ in range(300))
    assert events(coast) == [] and coast[-1]["status"] == "EMPTY_OFF"

    fixed = engine(policy=dict(POLICY_CFG), decision={"alert_after_s": 4})
    outputs = [fixed.step(0, 1, "ON") for _ in range(10)]
    assert events(outputs) == ["open"]
    assert outputs[-1]["situation"] == "NO_SESSION" and outputs[-1]["action"] == "ALERT"


def test_policy_change_records_situation_and_action_with_reason():
    eng = engine()
    now = datetime(2026, 9, 3, 14)
    theory = session("THEORY", now, now + timedelta(minutes=50))
    first = run_tick(eng, now, context(now, current=theory))
    assert first["policy_change"]["to_situation"] == "IN_SESSION"
    assert first["policy_change"]["reason"] == "in_session_alert_disabled"
    second = run_tick(eng, now + timedelta(seconds=1), context(now + timedelta(seconds=1), current=theory))
    assert second["policy_change"] is None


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
