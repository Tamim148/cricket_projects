"""Pick the best fantasy team for an IPL match, backtested by season.

    python fantasy.py            train, backtest, write site/fantasy-model.js
    python fantasy.py --refresh  re-download the Cricsheet data first

1. Score what every player really did, using Dream11's published points.
2. Predict each player's points from what was known before the match.
3. Choose the 11 players, captain and vice-captain with the most predicted points,
   within the budget and team rules (integer linear programming).
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import LinearRegression

from cricket_data import RENAMED, ROOT, by_date, parse, raw_matches
from predictor import FIRST_TEST_SEASON

ROLES = ["WK", "BAT", "AR", "BOWL"]
# The classic contest rules. Prices are ours: Dream11's are not published anywhere free.
RULES = {"players": 11, "budget": 100, "from_one_team": 7, "from_one_role": 8, "captain": 2, "vice": 1.5}


def highest(value, steps):
    """Bonus for the best step reached: highest(60, [(50, 8), (25, 4)]) is 8."""
    return next((bonus for least, bonus in steps if value >= least), 0)


def strike_rate_points(runs, balls):
    if balls < 10:
        return 0
    rate = 100 * runs / balls
    if rate <= 70:
        return -6 if rate < 50 else -4 if rate < 60 else -2
    return 6 if rate > 170 else 4 if rate > 150 else 2 if rate >= 130 else 0


def economy_points(conceded, balls):
    if balls < 12:
        return 0
    rate = 6 * conceded / balls
    if rate <= 7:
        return 6 if rate < 5 else 4 if rate < 6 else 2
    return -6 if rate > 12 else -4 if rate > 11 else -2 if rate >= 10 else 0


def match_stats(raw):
    """What each player did in one match: player id -> counts."""
    ids = raw["info"]["registry"]["people"]
    stats = {ids[name]: defaultdict(int, name=name, team=RENAMED.get(team, team))
             for team, names in raw["info"]["players"].items() for name in names}
    for innings in raw["innings"]:
        if innings.get("super_over"):
            continue
        for over in innings.get("overs", []):
            conceded, legal = defaultdict(int), defaultdict(int)
            for ball in over["deliveries"]:
                extras, scored = ball.get("extras", {}), ball["runs"]["batter"]
                batter, bowler = stats[ids[ball["batter"]]], stats[ids[ball["bowler"]]]
                is_legal = "wides" not in extras and "noballs" not in extras
                batter["runs"] += scored
                batter["faced"] += "wides" not in extras
                if not ball["runs"].get("non_boundary"):
                    batter["fours"] += scored == 4
                    batter["sixes"] += scored == 6
                bowler["bowled"] += is_legal
                bowler["dots"] += is_legal and scored == 0
                conceded[ids[ball["bowler"]]] += scored + extras.get("wides", 0) + extras.get("noballs", 0)
                legal[ids[ball["bowler"]]] += is_legal
                for wicket in ball.get("wickets", []):
                    kind = wicket["kind"]
                    if kind in ("retired hurt", "retired out", "obstructing the field"):
                        continue
                    stats[ids[wicket["player_out"]]]["out"] = 1
                    if kind != "run out":
                        bowler["wickets"] += 1
                        bowler["bowled_lbw"] += kind in ("bowled", "lbw")
                    if kind == "caught and bowled":
                        bowler["catches"] += 1
                    # Substitute fielders score nothing; a run out goes to the last two who touched the ball.
                    names = [f["name"] for f in wicket.get("fielders", []) if "name" in f and not f.get("substitute")]
                    for name in names[-2:]:
                        fielder = stats[ids[name]]
                        fielder["catches"] += kind == "caught"
                        fielder["stumpings"] += kind == "stumped"
                        if kind == "run out":
                            fielder["direct_hits" if len(wicket["fielders"]) == 1 else "assists"] += 1
            for player, runs in conceded.items():
                stats[player]["conceded"] += runs
                stats[player]["maidens"] += runs == 0 and legal[player] >= 6
    return stats


def points(s, role):
    """Dream11's T20 points (dream11.com/games/how-to-play, read December 2026): (batting, bowling, fielding)."""
    batting = s["runs"] + 4 * s["fours"] + 6 * s["sixes"] + highest(s["runs"], [(100, 16), (75, 12), (50, 8), (25, 4)])
    if role != "BOWL":
        batting += strike_rate_points(s["runs"], s["faced"]) - 2 * (s["out"] and s["runs"] == 0)
    bowling = (s["dots"] + 30 * s["wickets"] + 8 * s["bowled_lbw"] + 12 * s["maidens"]
               + highest(s["wickets"], [(5, 12), (4, 8), (3, 4)]) + economy_points(s["conceded"], s["bowled"]))
    fielding = (8 * s["catches"] + 4 * (s["catches"] >= 3) + 12 * s["stumpings"] + 12 * s["direct_hits"] + 6 * s["assists"])
    return batting, bowling, fielding + 4             # everyone here was in the line-up


def find_roles(matches):
    """WK, BAT, AR or BOWL for each player, judged from what they do across their career."""
    total = defaultdict(lambda: defaultdict(int))
    for m in matches:
        for player, s in m["stats"].items():
            total[player]["matches"] += 1
            for key in ("faced", "bowled", "stumpings"):
                total[player][key] += s[key]
    roles = {}
    for player, t in total.items():
        bowls, bats = t["bowled"] / t["matches"] >= 6, t["faced"] / t["matches"] >= 5
        roles[player] = "WK" if t["stumpings"] and not bowls else "AR" if bowls and bats else "BOWL" if bowls else "BAT"
    return roles


def load_matches(refresh=False):
    matches = [{**parse(raw), "stats": match_stats(raw)} for raw in raw_matches(refresh)]
    return sorted((m for m in matches if m["won"] is not None or m["tie"]), key=by_date)


class Records:
    """Every player's points so far. Read a match's features first, then add the match."""

    def __init__(self):
        self.points = defaultdict(list)               # player -> points in each match, oldest first
        self.by_role = {role: [50.0] for role in ROLES}

    def features(self, player, role):
        past = np.array(self.points[player])
        usual = float(np.mean(self.by_role[role][-600:]))   # what this kind of player normally scores
        career = (past.sum() + 8 * usual) / (len(past) + 8)  # pulled towards usual for newcomers
        weight = 0.85 ** np.arange(len(past))[::-1]         # latest match counts most
        form = (past @ weight + 3 * usual) / (weight.sum() + 3)
        return [career, form, usual]


def add_players(matches, roles):
    """Give each match a list of its players, with features from before it and points from it."""
    records = Records()
    for m in matches:
        m["players"] = [{"id": i, "name": s["name"], "team": s["team"], "role": roles[i],
                         "x": records.features(i, roles[i]), "points": sum(points(s, roles[i]))}
                        for i, s in m["stats"].items()]
        # Better career average, higher price: 8.75 credits on average, in half-credit steps from 7 to 11.
        career = np.array([p["x"][0] for p in m["players"]])
        spread = career.std() or 1                    # zero in the very first match, when nobody has a record
        prices = np.clip(np.round(2 * (8.75 + 1.25 * (career - career.mean()) / spread)) / 2, 7, 11)
        for p, price in zip(m["players"], prices):
            p["price"] = float(price)
            records.points[p["id"]].append(p["points"])
            records.by_role[p["role"]].append(p["points"])


def predict(matches):
    """Each season is predicted by a model that only saw earlier seasons."""
    for season in range(FIRST_TEST_SEASON, matches[-1]["season"] + 1):
        past = [p for m in matches if m["season"] < season for p in m["players"]]
        model = LinearRegression().fit([p["x"] for p in past], [p["points"] for p in past])
        for m in matches:
            if m["season"] == season:
                for p, guess in zip(m["players"], model.predict([p["x"] for p in m["players"]])):
                    p["predicted"] = float(guess)


def best_team(players, values):
    """The legal team with the highest total value: (11 positions, captain, vice-captain)."""
    n, values = len(players), np.asarray(values, float)
    # Three yes/no questions per player: picked? captain? vice-captain?
    picked, captain, vice = np.split(np.eye(3 * n), 3)
    rows, low, high = [], [], []

    def rule(row, least, most):
        rows.append(row), low.append(least), high.append(most)

    rule(picked.sum(0), RULES["players"], RULES["players"])
    rule(captain.sum(0), 1, 1)
    rule(vice.sum(0), 1, 1)
    rule(np.array([p["price"] for p in players]) @ picked, 0, RULES["budget"])
    for role in {p["role"] for p in players}:
        rule(np.array([p["role"] == role for p in players]) @ picked, 1, RULES["from_one_role"])
    for team in {p["team"] for p in players}:
        rule(np.array([p["team"] == team for p in players]) @ picked, 0, RULES["from_one_team"])
    for i in range(n):                                # only a picked player can lead, and in one job only
        rule(captain[i] + vice[i] - picked[i], -np.inf, 0)

    worth = values @ (picked + (RULES["captain"] - 1) * captain + (RULES["vice"] - 1) * vice)
    answer = milp(-worth, constraints=LinearConstraint(np.array(rows), low, high),
                  integrality=np.ones(3 * n), bounds=Bounds(0, 1))   # milp minimises, so flip the sign
    if answer.x is None:
        raise ValueError(f"no legal team: {answer.message}")
    chosen = answer.x.round().astype(int).reshape(3, n)
    return [int(i) for i in np.flatnonzero(chosen[0])], int(chosen[1].argmax()), int(chosen[2].argmax())


def greedy_team(players, values):
    """Without an optimiser: keep taking the best player you can still afford and fit."""
    prices, everyone, team = np.array([p["price"] for p in players]), {p["role"] for p in players}, []
    for i in np.argsort(-np.asarray(values)):
        trial = [*team, int(i)]
        spare = RULES["players"] - len(trial)
        if spare < 0:
            break
        cheapest_finish = prices[trial].sum() + np.sort(np.delete(prices, trial))[:spare].sum()
        fits = (cheapest_finish <= RULES["budget"]
                and len(everyone - {players[j]["role"] for j in trial}) <= spare
                and max(Counter(players[j]["team"] for j in trial).values()) <= RULES["from_one_team"]
                and max(Counter(players[j]["role"] for j in trial).values()) <= RULES["from_one_role"])
        if fits:
            team = trial
    return team, team[0], team[1]


def team_points(players, team):
    chosen, captain, vice = team
    return (sum(players[i]["points"] for i in chosen) + (RULES["captain"] - 1) * players[captain]["points"]
            + (RULES["vice"] - 1) * players[vice]["points"])


def pick_teams(players, seed):
    """One team per strategy for one match."""
    predicted = [p["predicted"] for p in players]
    luck = np.random.default_rng(seed).random(len(players))
    return {
        "model": best_team(players, predicted),
        "greedy": greedy_team(players, predicted),
        "form": best_team(players, [p["x"][1] for p in players]),
        "stars": best_team(players, [p["price"] for p in players] + luck / 100),   # luck only breaks ties
        "random": best_team(players, luck),
        "perfect": best_team(players, [p["points"] for p in players]),
    }


def report(matches, teams):
    season = np.array([m["season"] for m in matches])
    scores = {name: np.array([team_points(m["players"], t[name]) for m, t in zip(matches, teams)]) for name in teams[0]}
    # The inputs were picked on seasons before 2019, so only the later period is a fair test of them.
    return [{"label": label, "matches": int(rows.sum()), **{name: float(s[rows].mean()) for name, s in scores.items()},
             "beats_stars": float(np.mean(scores["model"][rows] > scores["stars"][rows]))}
            for label, rows in [("2011–2018", season < 2019), (f"2019–{season.max()}", season >= 2019)]]


def main():
    matches = load_matches("--refresh" in sys.argv)
    add_players(matches, find_roles(matches))
    predict(matches)
    tested = [m for m in matches if m["season"] >= FIRST_TEST_SEASON]
    # Strip each match to its players, so little has to be copied to the other processes.
    teams = Parallel(n_jobs=6)(delayed(pick_teams)(m["players"], seed) for seed, m in enumerate(tested))
    summary = report(tested, teams)

    shown = [(m, t) for m, t in zip(tested, teams) if m["season"] > tested[-1]["season"] - 3]
    data = {
        "through": matches[-1]["date"], "rules": RULES, "backtest": summary,
        "games": [{"date": m["date"], "venue": m["venue"], "teams": [m["bat"], m["chase"]],
                   # name, team (0 or 1), role, price, career average, recent form, predicted, real points
                   "players": [[p["name"], int(p["team"] != m["bat"]), p["role"], p["price"], round(p["x"][0]),
                                round(p["x"][1]), round(p["predicted"], 1), p["points"]] for p in m["players"]],
                   "model": t["model"], "perfect": t["perfect"]} for m, t in reversed(shown)],
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=float)
    (ROOT / "site" / "fantasy-model.js").write_text(f"const FANTASY = {text};\n", encoding="utf-8")

    for row in summary:
        print(f"{row['label']} ({row['matches']} matches), average points: "
              + ", ".join(f"{k} {row[k]:.0f}" for k in teams[0]) + f"; beats stars in {row['beats_stars']:.0%}")


if __name__ == "__main__":
    main()
