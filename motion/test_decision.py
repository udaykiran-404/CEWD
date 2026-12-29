"""Unit tests for decision.py. Run from this folder:  py test_decision.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from decision import DecisionEngine

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "config.yaml")))["decision"]


def run(seq, **over):
    """seq: list of (person_count, light_count, fan_state), one per second."""
    cfg = dict(CFG, **over)
    eng, out = DecisionEngine(cfg, 1.0), []
    for p, l, f in seq:
        out.append(eng.step(p, l, f))
    return out


def events(out):
    return [(i, o["event"]) for i, o in enumerate(out) if o["event"]]


def test_occupied_never_alerts():
    out = run([(2, 1, "ON")] * 400)
    assert events(out) == [] and out[-1]["status"] == "NORMAL"


def test_alert_opens_and_closes_when_person_arrives():
    seq = [(1, 0, "ON")] * 30 + [(0, 1, "ON")] * 200 + [(1, 1, "ON")] * 20
    out = run(seq, alert_after_s=60)
    ev = events(out)
    assert [e for _, e in ev] == ["open", "close"], ev
    t_open = ev[0][0]
    assert 30 + 5 + 55 <= t_open <= 30 + 5 + 65, t_open          # ~5 s smoothing + 60 s timer
    assert ev[1][0] <= 230 + 5 and out[ev[1][0]]["close_reason"] == "person_arrived"
    assert out[t_open]["reasons"] == ["fan", "light"]


def test_fan_coasting_does_not_alert():
    # fan keeps reading ON for 80 s after switch-off, light OFF the whole time, then OFF
    seq = [(0, 0, "ON")] * 80 + [(0, 0, "OFF")] * 300
    out = run(seq, alert_after_s=120)
    assert events(out) == []
    assert out[-1]["status"] == "EMPTY_OFF"


def test_bag_false_positive_flicker_suppresses_alert():
    seq = [((1 if i % 3 == 0 else 0), 1, "ON") for i in range(300)]   # person seen 1 tick in 3
    assert events(run(seq, alert_after_s=60)) == []


def test_unknown_inputs_never_alert():
    out = run([(0, 0, "UNKNOWN")] * 600, alert_after_s=60)
    assert events(out) == [] and out[-1]["status"] == "UNKNOWN"


def test_alert_closes_when_appliances_off():
    seq = [(0, 1, "ON")] * 100 + [(0, 0, "OFF")] * 60
    out = run(seq, alert_after_s=40)
    ev = events(out)
    assert [e for _, e in ev] == ["open", "close"] and out[ev[1][0]]["close_reason"] == "appliances_off"


def test_single_person_blip_does_not_close_alert():
    seq = [(0, 1, "ON")] * 80 + [(1, 1, "ON")] * 1 + [(0, 1, "ON")] * 40
    out = run(seq, alert_after_s=40)
    assert [e for _, e in events(out)] == ["open"], events(out)


def test_three_consecutive_person_ticks_close_alert():
    seq = [(0, 1, "ON")] * 80 + [(1, 1, "ON")] * 3 + [(0, 1, "ON")] * 5
    out = run(seq, alert_after_s=40)
    assert [e for _, e in events(out)] == ["open", "close"], events(out)


def test_no_alert_during_warmup():
    out = run([(0, 1, "ON")] * 8, alert_after_s=1, warmup_s=10)
    assert events(out) == [] and out[-1]["status"] == "WARMUP"


def test_invalidating_view_closes_alert_and_clears_temporal_state():
    eng = DecisionEngine(dict(CFG, alert_after_s=1), 1.0)
    for _ in range(20):
        out = eng.step(0, 1, "ON")
    assert out["status"] == "ALERT"
    assert eng.invalidate_view() is True
    assert eng.invalidate_view() is False
    out = eng.step(0, 0, "UNKNOWN")
    assert out["status"] == "WARMUP"
    assert out["event"] is None


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    sys.exit(1 if fails else 0)
