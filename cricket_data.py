"""Shared by every cricket project: download the Cricsheet IPL data and parse it.

    from cricket_data import load
    matches = load()          # a list of dicts, oldest match first
"""
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
ZIP = ROOT / "data" / "ipl_json.zip"
URL = "https://cricsheet.org/downloads/ipl_json.zip"

# Same franchise or same ground under a new name. Deccan Chargers -> Sunrisers is a new franchise.
RENAMED = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium",
}


def wickets_in(ball):
    return sum(w["kind"] != "retired hurt" for w in ball.get("wickets", []))


def parse_chase(innings, target):
    """Second innings -> one dict per delivery, holding the state just BEFORE it was bowled."""
    balls, needed, lost = [], target, 0
    for over in innings.get("overs", []):
        legal = 0
        for ball in over["deliveries"]:
            extras = ball.get("extras", {})
            is_legal = "wides" not in extras and "noballs" not in extras
            balls.append({
                "over": over["over"],
                # Umpires sometimes miscount an over, so never let one run past its sixth ball.
                "left": (19 - over["over"]) * 6 + max(6 - legal, 1),
                "needed": needed, "lost": lost,
                "runs": ball["runs"]["total"], "wickets": wickets_in(ball), "legal": is_legal,
                "batter": ball["batter"], "bowler": ball["bowler"],
            })
            needed -= ball["runs"]["total"]
            lost += wickets_in(ball)
            legal += is_legal
    return balls


def parse(match):
    """One Cricsheet match -> the few fields the models need."""
    info, innings = match["info"], [i for i in match["innings"] if not i.get("super_over")]
    outcome = info["outcome"]
    bat = RENAMED.get(innings[0]["team"], innings[0]["team"])
    teams = [RENAMED.get(t, t) for t in info["teams"]]
    winner = outcome.get("winner")
    super_over = outcome.get("eliminator")

    # State at the end of each over: by_over[k] = (runs, wickets) after k overs.
    runs = wickets = 0
    by_over = [(0, 0)]
    for over in innings[0].get("overs", []):
        for ball in over["deliveries"]:
            runs += ball["runs"]["total"]
            wickets += wickets_in(ball)
        by_over.append((runs, wickets))

    target = innings[1].get("target", {}) if len(innings) > 1 else {}
    # Rain-shortened matches would teach the models the wrong totals.
    full = len(innings) > 1 and outcome.get("method") is None and target.get("overs", 20) == 20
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
        # The same, but a tie goes to whoever won the super over
        "won_in_the_end": None if not (winner or super_over)
                          else int(RENAMED.get(winner or super_over, winner or super_over) == bat),
        "by_over": by_over,
        "score": runs,
        "full": full,
        "chase_balls": parse_chase(innings[1], runs + 1) if full else [],
    }


def raw_matches(refresh=False):
    """Every match file, untouched, for projects that need more than parse() keeps."""
    if refresh or not ZIP.exists():
        ZIP.parent.mkdir(exist_ok=True)
        part = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(ZIP)                             # a failed download never clobbers good data
    with zipfile.ZipFile(ZIP) as z:
        for name in z.namelist():
            if name.endswith(".json"):
                yield json.loads(z.read(name))


def by_date(m):
    return m["date"], m["order"]


def load(refresh=False):
    return sorted((parse(raw) for raw in raw_matches(refresh)), key=by_date)
