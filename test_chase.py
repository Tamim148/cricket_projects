"""Run: python test_chase.py   (needs Node.js for the browser check)"""
import json
import subprocess

import numpy as np

import chase
from cricket_data import ROOT, load, parse_chase
from predictor import add_features


def ball(runs, **extra):
    return {"runs": {"total": runs}, "batter": "A", "bowler": "B", **extra}


def test_parse_chase():
    over = [ball(1, extras={"wides": 1}), ball(4), ball(0, wickets=[{"kind": "bowled"}])] + [ball(0)] * 5
    balls = parse_chase({"overs": [{"over": 19, "deliveries": over}]}, 10)
    assert [b["left"] for b in balls] == [6, 6, 5, 4, 3, 2, 1, 1]   # a wide uses no ball, a 7th legal ball stays on 1
    assert [(b["needed"], b["lost"]) for b in balls[:4]] == [(10, 0), (9, 0), (5, 0), (5, 1)]
    assert [chase.outcome(b) for b in balls[:3]] == [7, 4, 6]


def test_real_chases_end_correctly(matches):
    """Rebuilding each chase ball by ball must reach the result that really happened."""
    for m in matches:
        if m["chase_balls"] and m["won_in_the_end"] is not None:
            last = m["chase_balls"][-1]
            short_by = last["needed"] - last["runs"]
            assert (short_by == 1) if m["tie"] else (short_by <= 0) == (m["won"] == 0), m["date"]


def test_last_ball_by_hand(model, win, recent):
    """Needing 2 off the last ball: win with 2+, super over with 1, and a wide replays the ball needing 1."""
    p = model.predict_proba(chase.features(np.array([1]), 5, np.array([2, 1]), recent))
    needing_1 = (p[1, 1:6].sum() + 0.5 * (p[1, 0] + p[1, 6]) + p[1, 7] + p[1, 8])
    needing_2 = p[0, 2:6].sum() + 0.5 * p[0, 1] + p[0, 7] * needing_1 + p[0, 8]
    assert np.isclose(win[1, 5, 1], needing_1) and np.isclose(win[1, 5, 2], needing_2)


def test_common_sense(win):
    """Smooth curves bend slightly the wrong way where real data is thin, so allow one percentage point."""
    slack = 0.01
    assert win.min() >= 0 and win.max() <= 1 + 1e-9
    assert (np.diff(win, axis=2) <= slack).all(), "needing more runs must not help"
    assert (np.diff(win[1:], axis=1) <= slack).all(), "losing a wicket must not help"
    assert (np.diff(win[:, :10], axis=0) >= -slack).all(), "having more balls must not hurt"


def test_browser_matches_python(shipped, win):
    """The page's own code and published model file must give Python's answers, calibration included."""
    states = [(left, lost, needed) for left in range(1, 121, 7) for lost in range(10) for needed in range(1, 301, 13)]
    script = ((ROOT / "site" / "chase-core.js").read_text(encoding="utf-8") + (ROOT / "site" / "chase-model.js").read_text(encoding="utf-8")
              + f"\nconst win = solveChase(CHASE); const states = {json.dumps(states)};"
              + "\nprocess.stdout.write(JSON.stringify([Array.from(win), states.map(s => winChance(CHASE, win, ...s))]));")
    out = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    raw, final = (np.array(x) for x in json.loads(out))
    assert np.abs(raw.reshape(win.shape) - win).max() < 1e-6, "run chase.py again: the published model is out of date"
    left, lost, needed = np.array(states).T
    assert np.abs(final - chase.calibrate(win[left, lost, needed], left, shipped["calibration"])).max() < 1e-4


if __name__ == "__main__":
    matches = load()
    recent = add_features(matches).recent()
    _, t = chase.balls_table(matches)
    model = chase.fit(t["x"], t["outcome"])
    win = chase.solve(model, recent)
    test_parse_chase()
    test_real_chases_end_correctly(matches)
    test_last_ball_by_hand(model, win, recent)
    shipped = json.loads((ROOT / "site" / "chase-model.js").read_text(encoding="utf-8")[len("const CHASE = "):-2])
    test_browser_matches_python(shipped, win)
    test_common_sense(win)
    middle = win[1:, :10]                             # the same rules must survive calibration
    final = chase.calibrate(middle[:, :, 1:], np.arange(1, 121)[:, None, None], shipped["calibration"])
    test_common_sense(np.concatenate([middle[:, :, :1], final], axis=2))
    print("ok")
