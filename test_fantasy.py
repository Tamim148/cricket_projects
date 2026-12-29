"""Run: python test_fantasy.py"""
import copy
import json
from collections import Counter
from itertools import combinations

import numpy as np

import fantasy as f
from cricket_data import ROOT


def test_points_on_real_scorecards(matches, roles):
    def score(date, name):
        m = next(m for m in matches if m["date"] == date and any(s["name"] == name for s in m["stats"].values()))
        return next(f.points(s, roles[i]) for i, s in m["stats"].items() if s["name"] == name)
    # McCullum 158* (73): 10 fours, 13 sixes, 1 catch. 158 + 40 + 78 + 16 for the century + 6 strike rate
    assert score("2008-04-18", "BB McCullum") == (298, 0, 12)
    # Rashid Khan 3 for 37 in 4 overs: 6 dots, 1 bowled or lbw. 6 + 90 + 8 + 4 for three wickets, economy 9.25
    assert score("2023-04-09", "Rashid Khan")[1:] == (108, 4)


def test_point_bands():
    assert [f.strike_rate_points(r, 10) for r in (4, 5, 6, 7, 8, 13, 15, 16, 17, 18)] == [-6, -4, -2, -2, 0, 2, 2, 4, 4, 6]
    assert f.strike_rate_points(0, 9) == 0 and f.economy_points(0, 11) == 0
    assert [f.economy_points(r, 12) for r in (9, 10, 12, 14, 15, 20, 22, 23, 24, 25)] == [6, 4, 2, 2, 0, -2, -2, -4, -4, -6]
    assert f.highest(100, [(100, 16), (75, 12)]) == 16


def is_legal(players, team):
    chosen, captain, vice = team
    picked = [players[i] for i in chosen]
    return (len(set(chosen)) == 11 and captain in chosen and vice in chosen and captain != vice
            and sum(p["price"] for p in picked) <= 100
            and max(Counter(p["team"] for p in picked).values()) <= 7
            and max(Counter(p["role"] for p in picked).values()) <= 8
            and {p["role"] for p in picked} == {p["role"] for p in players})


def test_optimiser_finds_the_true_best():
    """Small enough to try every possible team, so we know the right answer."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        players = [{"team": "AB"[i % 2], "role": f.ROLES[i % 4], "price": float(rng.integers(14, 21)) / 2,
                    "points": float(rng.integers(0, 150))} for i in range(14)]
        worth = [p["points"] for p in players]
        best = 0
        for chosen in combinations(range(14), 11):
            captain, vice = sorted(chosen, key=lambda i: -worth[i])[:2]
            if is_legal(players, (chosen, captain, vice)):
                best = max(best, f.team_points(players, (chosen, captain, vice)))
        team = f.best_team(players, worth)
        assert best and is_legal(players, team) and f.team_points(players, team) == best


def test_no_future_leakage(matches, roles):
    """A match's features and prices must not change when it, or anything after it, changes."""
    cut = [copy.deepcopy(m) for m in matches[:300]]
    for s in cut[-1]["stats"].values():
        s["runs"] = 999
    full = [dict(m) for m in matches[:400]]
    f.add_players(cut, roles)
    f.add_players(full, roles)
    for a, b in zip(cut, full):
        assert [(p["x"], p["price"]) for p in a["players"]] == [(p["x"], p["price"]) for p in b["players"]]


def test_published_teams():
    data = json.loads((ROOT / "site" / "fantasy-model.js").read_text(encoding="utf-8")[len("const FANTASY = "):-2])
    for game in data["games"]:
        players = [dict(zip(["name", "team", "role", "price", "career", "form", "predicted", "points"], p)) for p in game["players"]]
        assert is_legal(players, game["model"]) and is_legal(players, game["perfect"])
        assert f.team_points(players, game["perfect"]) >= f.team_points(players, game["model"])


if __name__ == "__main__":
    matches = f.load_matches()
    roles = f.find_roles(matches)
    test_points_on_real_scorecards(matches, roles)
    test_point_bands()
    test_optimiser_finds_the_true_best()
    test_no_future_leakage(matches, roles)
    test_published_teams()
    print("ok")
