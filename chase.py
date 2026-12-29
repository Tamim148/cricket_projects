"""Ball-by-ball win chance for an IPL chase (a WASP-style model), backtested by season.

    python chase.py            train, backtest, write site/chase-model.js
    python chase.py --refresh  re-download the Cricsheet data first

1. Learn what the next ball is likely to do (dot, single, four, wicket...).
2. Work backwards from the last ball to get the win chance of every situation.
3. Correct that chance using how earlier predictions turned out.
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cricket_data import ROOT, load
from predictor import FIRST_TEST_SEASON, add_features

MAX_NEEDED = 300
# What one ball can do: (label, runs, wickets, uses up a ball)
# shortcut: rare totals join the nearest outcome (5 -> 4, 2 off a wide -> 1), split them if runs drift.
OUTCOMES = [
    ("Dot ball", 0, 0, True), ("1 run", 1, 0, True), ("2 runs", 2, 0, True), ("3 runs", 3, 0, True),
    ("Four", 4, 0, True), ("Six", 6, 0, True), ("Wicket", 0, 1, True),
    ("Wide or no-ball", 1, 0, False), ("Wide or no-ball to the boundary", 5, 0, False),
]


def outcome(ball):
    """Index into OUTCOMES for a ball that was really bowled."""
    if ball["wickets"]:
        return 6
    if not ball["legal"]:
        return 8 if ball["runs"] >= 4 else 7
    return {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 4}.get(ball["runs"], 5)


def features(left, lost, needed, recent):
    """The situation as numbers. Squares and products let a linear model bend."""
    l, w, rate = left / 120, lost / 10, np.minimum(needed / left, 3)  # rate = runs needed per ball
    return np.stack(np.broadcast_arrays(l, w, rate, recent / 200, l * l, w * w, rate * rate, w * l, rate * w, rate * l), -1)


def fit(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(x, y)


def solve(model, recent):
    """win[left, lost, needed] for every situation, found by working back from the end."""
    win = np.zeros((121, 11, MAX_NEEDED + 1))
    win[:, :, 0] = 1                                  # nothing left to get: won
    win[0, :, 1] = win[:, 10, 1] = 0.5                # scores level at the end: super over
    needed, lost = np.arange(1, MAX_NEEDED + 1), np.arange(10)
    after = [np.maximum(needed - runs, 0) for _, runs, _, _ in OUTCOMES]
    for left in range(1, 121):
        x = features(left, lost[:, None], needed[None], recent)
        p = model.predict_proba(x.reshape(-1, x.shape[-1])).reshape(10, MAX_NEEDED, -1)
        legal = sum(p[:, :, k] * win[left - 1, out:10 + out][:, after[k]]
                    for k, (_, _, out, uses_ball) in enumerate(OUTCOMES) if uses_ball)
        win[left, :10, 1:] = legal
        for _ in range(6):                            # an extra leads back to this same ball, so repeat until settled
            win[left, :10, 1:] = legal + sum(p[:, :, k] * win[left, :10][:, after[k]]
                                             for k, (_, _, _, uses_ball) in enumerate(OUTCOMES) if not uses_ball)
    return win


def calibration_inputs(raw, left):
    """Log-odds plus the balls still to come, so the correction can fade as the chase runs out."""
    p, ahead = np.clip(raw, 1e-6, 1 - 1e-6), np.sqrt(left / 120)
    z = np.log(p / (1 - p))
    return np.stack(np.broadcast_arrays(z, z * ahead, ahead), -1)


def fit_calibration(raw, left, won):
    """How earlier forecasts turned out -> four numbers that correct new ones."""
    model = LogisticRegression().fit(calibration_inputs(raw, left), won)
    return [*model.intercept_, *model.coef_[0]]


def calibrate(raw, left, numbers):
    corrected = 1 / (1 + np.exp(-(numbers[0] + calibration_inputs(raw, left) @ np.array(numbers[1:]))))
    return np.where(left == 1, raw, corrected)        # one ball left: nothing further ahead to correct for


def balls_table(matches):
    """Every ball of every decided chase as one row of numbers."""
    matches = [m for m in matches if m["chase_balls"] and m["won_in_the_end"] is not None]
    rows = [(m["season"], b["left"], b["lost"], b["needed"], m["recent"], outcome(b), 1 - m["won_in_the_end"], i)
            for i, m in enumerate(matches) for b in m["chase_balls"]]
    names = ["season", "left", "lost", "needed", "recent", "outcome", "won", "match"]
    t = dict(zip(names, np.array(rows).T))
    for name in names:
        if name != "recent":
            t[name] = t[name].astype(int)
    t["x"] = features(t["left"], t["lost"], t["needed"], t["recent"])
    return matches, t


def predict_season(t, season):
    """Uncalibrated win chances for one season, from a model that only saw earlier ones."""
    past, now = t["season"] < season, t["season"] == season
    win = solve(fit(t["x"][past], t["outcome"][past]), t["recent"][now][0])
    return win[t["left"][now], t["lost"][now], t["needed"][now]]


def backtest(t):
    season, won = t["season"], t["won"]
    # Two extra early seasons give the first calibration something to learn from.
    raw = np.full(len(won), np.nan)
    seasons = range(FIRST_TEST_SEASON - 2, season.max() + 1)
    for s, p in zip(seasons, Parallel(n_jobs=6)(delayed(predict_season)(t, s) for s in seasons)):
        raw[season == s] = p
    predictions = {name: np.full(len(won), np.nan) for name in ("model", "simple", "base")}
    for s in range(FIRST_TEST_SEASON, season.max() + 1):
        past, now = season < s, season == s
        scored = past & ~np.isnan(raw)
        numbers = fit_calibration(raw[scored], t["left"][scored], won[scored])
        predictions["model"][now] = calibrate(raw[now], t["left"][now], numbers)
        predictions["simple"][now] = fit(t["x"][past], won[past]).predict_proba(t["x"][now])[:, 1]
        predictions["base"][now] = won[past].mean()
    predictions["raw"] = raw
    return predictions


def log_loss_by_match(p, t, rows):
    """Average inside each match first, so a long chase does not count for more than a short one."""
    p = np.clip(p[rows], 1e-4, 1 - 1e-4)
    loss = -np.log(np.where(t["won"][rows] == 1, p, 1 - p))
    _, match = np.unique(t["match"][rows], return_inverse=True)
    return float(np.mean(np.bincount(match, loss) / np.bincount(match)))


def report(t, predictions):
    season, won, p = t["season"], t["won"], predictions["model"]
    latest = season.max()
    # The design was picked on seasons before 2019, so only the later period is a fair test of it.
    periods = [("2011–2018", (season >= FIRST_TEST_SEASON) & (season < 2019)), (f"2019–{latest}", season >= 2019)]
    fair = periods[1][1]
    bins = np.minimum((p[fair] * 10).astype(int), 9)
    halfway = fair & (t["left"] == 60)
    halfway[1:] &= ~halfway[:-1]                      # a wide can repeat ball 60, keep the first
    return {
        "loss": [{"label": label, "matches": len(np.unique(t["match"][rows])),
                  **{name: log_loss_by_match(q, t, rows) for name, q in predictions.items()}}
                 for label, rows in periods],
        "calibration": [{"said": float(p[fair][bins == b].mean()), "happened": float(won[fair][bins == b].mean()),
                         "balls": int((bins == b).sum())} for b in range(10)],
        "halfway": {"matches": int(halfway.sum()), "right": float(np.mean((p[halfway] > 0.5) == won[halfway])),
                    "chaser": float(won[halfway].mean())},
    }


def replays(matches, t, p, count=100):
    """The matches whose winner was closest to losing, with the forecasts made at the time."""
    found = []
    for i in np.unique(t["match"][t["season"] >= FIRST_TEST_SEASON]):
        m, chance = matches[i], p[t["match"] == i]
        if m["tie"]:
            continue                                  # settled by a super over, which these balls do not show
        lowest = float(min(chance if m["won"] == 0 else 1 - chance))
        found.append((lowest, m, chance))
    result = []
    for lowest, m, chance in sorted(found, key=lambda f: f[0])[:count]:
        names = sorted({b[role] for b in m["chase_balls"] for role in ("batter", "bowler")})
        result.append({
            "date": m["date"], "venue": m["venue"], "bat": m["bat"], "chase": m["chase"],
            "score": m["score"], "chased": m["won"] == 0, "lowest": round(lowest, 4), "names": names,
            "balls": [[b["over"], b["left"], b["needed"], b["lost"], b["runs"], b["wickets"], int(b["legal"]),
                       names.index(b["batter"]), names.index(b["bowler"]), round(float(c), 3)]
                      for b, c in zip(m["chase_balls"], chance)],
        })
    return result


def plain_coefficients(model):
    """Undo the scaling, so the page only needs intercept + coefficients * features."""
    scaler, logit = model
    coef = logit.coef_ / scaler.scale_
    return {"intercept": list(logit.intercept_ - coef @ scaler.mean_), "coef": coef.tolist()}


def main():
    matches = load("--refresh" in sys.argv)
    history = add_features(matches)
    through = matches[-1]["date"]
    matches, t = balls_table(matches)
    predictions = backtest(t)
    summary = report(t, predictions)
    scored = ~np.isnan(predictions["raw"])
    model = {
        "through": through, "matches": len(matches), "balls": len(t["won"]), "recent": history.recent(),
        "outcomes": OUTCOMES, "next_ball": plain_coefficients(fit(t["x"], t["outcome"])),
        "calibration": fit_calibration(predictions["raw"][scored], t["left"][scored], t["won"][scored]),
        "backtest": summary, "replays": replays(matches, t, predictions["model"]),
    }
    text = json.dumps(model, default=float, ensure_ascii=False, separators=(",", ":"))
    (ROOT / "site" / "chase-model.js").write_text(f"const CHASE = {text};\n", encoding="utf-8")

    print(f"{len(matches)} chases, {len(t['won'])} balls, through {through}")
    for row in summary["loss"]:
        print(f"{row['label']} log loss: model {row['model']:.4f}, before calibration {row['raw']:.4f}, "
              f"simple logistic {row['simple']:.4f}, base rate {row['base']:.4f}")
    h = summary["halfway"]
    print(f"after 10 overs the favourite won {h['right']:.1%} of {h['matches']} chases (always pick chaser {h['chaser']:.1%})")


if __name__ == "__main__":
    main()
