"""Run: python test_predictor.py"""
import copy

import numpy as np

import predictor as p
from cricket_data import load, parse


def ball(runs, **extra):
    return {"runs": {"batter": runs, "extras": 0, "total": runs}, **extra}


def test_parse():
    m = parse({
        "info": {"dates": ["2008-04-18"], "event": {}, "venue": "Feroz Shah Kotla, Delhi",
                 "teams": ["Delhi Daredevils", "Kings XI Punjab"],
                 "outcome": {"result": "tie", "eliminator": "Kings XI Punjab"}},
        "innings": [
            {"team": "Kings XI Punjab", "overs": [
                {"over": 0, "deliveries": [ball(4), ball(0, wickets=[{"kind": "bowled"}])]},
                {"over": 1, "deliveries": [ball(1, wickets=[{"kind": "retired hurt"}])]}]},
            {"team": "Delhi Daredevils", "target": {"overs": 20, "runs": 6}, "overs": []},
            {"team": "Delhi Daredevils", "super_over": True, "overs": []},
        ],
    })
    assert (m["bat"], m["chase"], m["venue"]) == ("Punjab Kings", "Delhi Capitals", "Arun Jaitley Stadium")
    assert m["by_over"] == [(0, 0), (4, 1), (5, 1)]   # retired hurt is not a wicket
    assert m["won"] is None and m["tie"] and m["full"]


def test_no_future_leakage(matches):
    """Features must not change when later matches, or the match's own result, change."""
    full, cut = copy.deepcopy(matches), copy.deepcopy(matches[:600])
    cut[-1].update(won=1 - (cut[-1]["won"] or 0), score=999)
    p.add_features(full)
    p.add_features(cut)
    for a, b in zip(full, cut):
        assert (a["win_x"], a["recent"], a["venue_effect"]) == (b["win_x"], b["recent"], b["venue_effect"])


def test_exported_coefficients(matches):
    """The page's plain arithmetic must equal scikit-learn's answer."""
    history = p.add_features(matches)
    errors = {k: {"model": [0.0]} for k in range(20)}
    model = p.export(matches, history, errors, {})["win"]
    x = np.array([[0.7, -0.2], [-1.1, 0.3]])
    expected = p.fit_win(matches).predict_proba(x)[:, 1]
    assert np.allclose(1 / (1 + np.exp(-(model["intercept"] + x @ model["coef"]))), expected)


if __name__ == "__main__":
    matches = load()
    test_parse()
    test_no_future_leakage(matches)
    test_exported_coefficients(matches)
    print("ok")
