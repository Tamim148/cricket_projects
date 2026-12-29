# Cricket analytics projects

Machine learning projects on IPL ball-by-ball data, each with a page you can play with and honest test results.

**Try them live:** https://tamim148.github.io/cricket_projects/site/

| Project | What it does | Result on seasons the model had not seen |
|---|---|---|
| **Score predictor** | Projects the first-innings total after any over | After 10 overs, misses by 16.3 runs on average (run rate: 23.2) |
| **Chase win chance** | Gives the win chance at any point in a chase, and replays the 100 greatest escapes ball by ball | After 10 overs, its favourite won 80% of 527 matches since 2019 (always picking the chaser: 53%) |
| **Fantasy team picker** | Predicts each player’s points, then finds the best legal team with integer linear programming. You can play against it | Averages 729 points a match over 541 matches since 2019 (most expensive players: 706) |

Everything is tested walk-forward: each season is predicted by models trained only on earlier seasons. The pages also show where the models fall short.

**How it all works:** [docs/](docs/README.md) explains the code step by step.

## Run it

```
uv venv .venv
uv pip install -r requirements.txt

.venv\Scripts\python predictor.py      # train and test project 1
.venv\Scripts\python chase.py          # train and test project 2
.venv\Scripts\python fantasy.py        # train and test project 3
.venv\Scripts\python test_predictor.py
.venv\Scripts\python test_chase.py     # also needs Node.js
.venv\Scripts\python test_fantasy.py

.venv\Scripts\python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Then open http://localhost:8000. Add `--refresh` to any training command to download the newest matches.

## Data

1,243 IPL matches from 2008 to 31 May 2026, from [Cricsheet](https://cricsheet.org/) under the ODC-By 1.0 licence.
