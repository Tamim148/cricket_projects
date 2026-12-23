"""IPL pre-game win and first-innings score predictor, backtested walk-forward by season.

    python predictor.py            train, backtest, write site/model.js
    python predictor.py --refresh  re-download the Cricsheet data first
"""
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
ZIP = ROOT / "data" / "ipl_json.zip"
URL = "https://cricsheet.org/downloads/ipl_json.zip"
FIRST_TEST_SEASON = 2011  # leaves three seasons to train on

# Same franchise or same ground under a new name. Deccan Chargers -> Sunrisers is a new franchise.
RENAMED = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium",
}


def parse(match):
    """One Cricsheet match -> the few fields the models need."""
    info, innings = match["info"], [i for i in match["innings"] if not i.get("super_over")]
    outcome = info["outcome"]
    bat = RENAMED.get(innings[0]["team"], innings[0]["team"])
    teams = [RENAMED.get(t, t) for t in info["teams"]]
    winner = outcome.get("winner")

    # State at the end of each over: by_over[k] = (runs, wickets) after k overs.
    runs = wickets = 0
    by_over = [(0, 0)]
    for over in innings[0].get("overs", []):
        for ball in over["deliveries"]:
            runs += ball["runs"]["total"]
            wickets += sum(w["kind"] != "retired hurt" for w in ball.get("wickets", []))
        by_over.append((runs, wickets))

    target = innings[1].get("target", {}) if len(innings) > 1 else {}
    return {
        "date": info["dates"][0],
        "order": info["event"].get("match_number", 999),  # playoffs carry a stage, not a number
        "season": int(info["dates"][0][:4]),
        "venue": RENAMED.get(info["venue"], info["venue"]),
        "bat": bat,
        "chase": next(t for t in teams if t != bat),
        # 1 = batting first won, 0 = chasing side won, None = tie or no result
        "won": None if winner is None else int(RENAMED.get(winner, winner) == bat),
        "tie": outcome.get("result") == "tie",
        "by_over": by_over,
        "score": runs,
        # Rain-shortened first innings would teach the score model the wrong totals.
        "full": len(innings) > 1 and outcome.get("method") is None and target.get("overs", 20) == 20,
    }


def load():
    with zipfile.ZipFile(ZIP) as z:
        matches = [parse(json.loads(z.read(n))) for n in z.namelist() if n.endswith(".json")]
    return sorted(matches, key=lambda m: (m["date"], m["order"]))


class History:
    """Everything known before a match. Read features first, then update()."""

    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.season = None
        self.scores = []                              # full first-innings totals, in order
        self.venue_dev = defaultdict(list)            # total minus the league average at the time
        self.played = defaultdict(int)                # team -> matches
        self.played_at = defaultdict(int)             # (team, venue) -> matches

    def recent(self):
        return float(np.mean(self.scores[-60:])) if self.scores else 160.0

    def venue_effect(self, venue):
        dev = self.venue_dev[venue]
        return sum(dev) / (len(dev) + 10)             # shrunk towards 0 for rarely used grounds

    def home(self, team, venue):
        """Share of the team's matches played at this ground: near 0.5 at home, near 0 away."""
        return self.played_at[team, venue] / (self.played[team] + 5)

    def win_features(self, bat, chase, venue):
        return [
            (self.elo[bat] - self.elo[chase]) / 100,
            self.home(bat, venue) - self.home(chase, venue),
        ]

    def new_season(self, season):
        if self.season not in (None, season):         # squads change, so pull ratings to the mean
            for team in self.elo:
                self.elo[team] = 1500 + 0.75 * (self.elo[team] - 1500)
        self.season = season

    def update(self, m):
        bat, chase, venue = m["bat"], m["chase"], m["venue"]
        if m["won"] is not None or m["tie"]:
            result = 0.5 if m["tie"] else m["won"]
            expected = 1 / (1 + 10 ** ((self.elo[chase] - self.elo[bat]) / 400))
            self.elo[bat] += 20 * (result - expected)
            self.elo[chase] -= 20 * (result - expected)
        if m["full"]:
            self.venue_dev[venue].append(m["score"] - self.recent())
            self.scores.append(m["score"])
        for team in (bat, chase):
            self.played[team] += 1
            self.played_at[team, venue] += 1


def add_features(matches):
    history = History()
    for m in matches:
        history.new_season(m["season"])
        m["win_x"] = history.win_features(m["bat"], m["chase"], m["venue"])
        m["recent"], m["venue_effect"] = history.recent(), history.venue_effect(m["venue"])
        history.update(m)
    return history


def score_rows(matches, over):
    """Innings still alive after `over` overs -> features, runs still to come."""
    alive = [m for m in matches if m["full"] and len(m["by_over"]) > over + 1 and m["by_over"][over][1] < 10]
    x = [[*m["by_over"][over], m["recent"], m["venue_effect"]] for m in alive]
    return np.array(x, float), np.array([m["score"] - m["by_over"][over][0] for m in alive], float)


def fit_win(matches):
    decided = [m for m in matches if m["won"] is not None]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit([m["win_x"] for m in decided], [m["won"] for m in decided])


def backtest(matches):
    """Each season is predicted by models that only saw earlier seasons."""
    win, errors = [], {k: {"model": [], "average": [], "run_rate": []} for k in range(20)}
    for season in sorted({m["season"] for m in matches if m["season"] >= FIRST_TEST_SEASON}):
        train = [m for m in matches if m["season"] < season]
        test = [m for m in matches if m["season"] == season]
        decided = [m for m in test if m["won"] is not None]
        p = fit_win(train).predict_proba([m["win_x"] for m in decided])[:, 1]
        base = np.mean([m["won"] for m in train if m["won"] is not None])
        win += [(season, m["won"], pi, base) for m, pi in zip(decided, p)]
        for k in range(20):
            x, y = score_rows(train, k)
            xt, yt = score_rows(test, k)
            errors[k]["model"] += list(yt - LinearRegression().fit(x, y).predict(xt))
            # Baseline: knows the over and how high-scoring recent matches are, but not this innings.
            errors[k]["average"] += list(yt - LinearRegression().fit(x[:, [2]], y).predict(xt[:, [2]]))
            if k:
                errors[k]["run_rate"] += list(yt - xt[:, 0] * (20 - k) / k)
    return np.array(win), errors


def report(win, errors):
    season, y, p, base = win.T
    mae = lambda e: round(float(np.mean(np.abs(e))), 1) if e else None
    periods = []
    # Features were picked on seasons before 2019, so only the later period is a fair test of them.
    for label, rows in [("2011–2018", season < 2019), (f"2019–{int(season.max())}", season >= 2019)]:
        periods.append({
            "label": label, "n": int(rows.sum()),
            "accuracy": np.mean((p[rows] > 0.5) == y[rows]), "chaser_accuracy": np.mean(y[rows] == 0),
            "log_loss": log_loss(y[rows], p[rows]), "log_loss_base": log_loss(y[rows], base[rows]),
            "brier": brier_score_loss(y[rows], p[rows]), "brier_base": brier_score_loss(y[rows], base[rows]),
        })
    return {
        "win": periods,
        "score_mae": [{"over": k, **{name: mae(e) for name, e in errors[k].items()}} for k in range(20)],
    }


def export(matches, history, errors, summary):
    """Plain coefficients, so the page can predict without a server."""
    scaler, logit = fit_win(matches)
    coef = logit.coef_[0] / scaler.scale_
    overs = []
    for k in range(20):
        fit = LinearRegression().fit(*score_rows(matches, k))
        low, high = np.quantile(errors[k]["model"], [0.1, 0.9])
        overs.append({"intercept": fit.intercept_, "coef": list(fit.coef_), "low": low, "high": high})
    latest = matches[-1]["season"]
    teams = sorted({m["bat"] for m in matches if m["season"] == latest} | {m["chase"] for m in matches if m["season"] == latest})
    venues = sorted({m["venue"] for m in matches if m["season"] >= latest - 1})
    # The next match belongs to a new season, so carry ratings over the same way training did.
    history.new_season(latest + 1)
    return {
        "through": matches[-1]["date"], "matches": len(matches), "first_test": FIRST_TEST_SEASON,
        "win": {"intercept": logit.intercept_[0] - coef @ scaler.mean_, "coef": list(coef)},
        "overs": overs, "recent": history.recent(),
        "teams": {t: {"elo": history.elo[t], "home": {v: history.home(t, v) for v in venues}} for t in teams},
        "venues": {v: history.venue_effect(v) for v in venues},
        "backtest": summary,
    }


def main():
    if "--refresh" in sys.argv or not ZIP.exists():
        ZIP.parent.mkdir(exist_ok=True)
        part = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(ZIP)                             # a failed download never clobbers good data
    matches = load()
    history = add_features(matches)
    win, errors = backtest(matches)
    summary = report(win, errors)
    out = ROOT / "site" / "model.js"
    out.parent.mkdir(exist_ok=True)
    model = export(matches, history, errors, summary)
    out.write_text("const MODEL = " + json.dumps(model, default=float) + ";\n", encoding="utf-8")

    print(f"{len(matches)} matches through {matches[-1]['date']}; {len(win)} predicted out of sample")
    for w in summary["win"]:
        print(f"win    {w['label']}: accuracy {w['accuracy']:.1%} (always pick chaser {w['chaser_accuracy']:.1%})  "
              f"log loss {w['log_loss']:.4f} (base rate {w['log_loss_base']:.4f})")
    for row in summary["score_mae"][::5]:
        print(f"score  after over {row['over']:>2}: off by {row['model']} runs "
              f"(league average {row['average']}, run rate {row['run_rate']})")


if __name__ == "__main__":
    main()
