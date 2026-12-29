# Start here

These notes explain every project in this repo: what it does, how each part of the code works, and which machine learning (ML) idea it teaches.

| Read in this order | What it covers |
|---|---|
| [00. The shared data code](00-shared-data.md) | How raw cricket files become clean Python data. Every project uses it. |
| [01. Score predictor](01-score-predictor.md) | Linear regression, logistic regression, Elo ratings, honest testing |
| [02. Chase win chance](02-chase-win-chance.md) | Predicting categories, dynamic programming, calibration |
| [03. Fantasy team picker](03-fantasy-team-picker.md) | Optimisation, and making good decisions from weak predictions |

A good way to use them: open the code next to the notes, read one section, change one number in the code, run it, and see what happens. Each project page ends with exercises for this.

## The big picture

```
Cricsheet zip file            real matches, ball by ball
      |
cricket_data.py               cleans it up; shared by every project
      |
      +-- predictor.py        project 1: trains and tests, writes site/model.js
      |
      +-- chase.py            project 2: trains and tests, writes site/chase-model.js
      |
      +-- fantasy.py          project 3: trains and tests, writes site/fantasy-model.js
                 |
               site/          web pages that read those files; no server needed
```

Python does the learning. It saves what it learned as plain numbers. The web page reads those numbers and does simple arithmetic, so it works on any free static host.

## ML words, in cricket terms

| Word | Meaning | Example here |
|---|---|---|
| **Feature** | A number you give the model | Wickets lost |
| **Target** (or label) | What you want it to predict | The final score |
| **Training** | Finding the numbers that best fit past examples | Learning that a lost wicket after 10 overs costs about 7 runs |
| **Coefficient** | One of those learned numbers | That "about 7 runs" |
| **Regression** | Predicting an amount | Final score |
| **Classification** | Predicting which category | Dot, single, four, six, wicket |
| **Probability** | A chance between 0 and 1 | 0.46 means 46% |
| **Baseline** | A simple method you must beat | "Always pick the chasing side" |
| **Overfitting** | Learning flukes from the past that do not repeat | A win model that looks good up to 2018 and fails after |
| **Data leakage** | Letting the model see something it could not have known yet | Using a match's own result to rate the teams before it |
| **Walk-forward test** | Train on the past, predict the next season, move on one season, repeat | Predict 2015 using only 2008–2014 |
| **MAE** (mean absolute error) | On average, how far off you were | 16 runs |
| **Log loss** | Marks a probability; being confident and wrong costs a lot. Lower is better | Always saying 50% scores 0.693 |
| **Optimisation** | Finding the best choice when there are limits | The best 11 for 100 credits |
| **Calibration** | Whether "70%" really happens 70% of the time | The dots on the dashed line in project 2 |

## Roadmap

Cricket projects from the learning guide, easiest first. The AI project comes before the database, because the goal is an AI engineer or forward deployed engineer role.

| # | Project | Main skill | Status |
|---|---|---|---|
| 1 | Score predictor | Regression, honest testing | Done |
| 2 | Chase win chance | Dynamic programming, calibration | Done |
| 3 | Fantasy team picker | Optimisation (integer linear programming) | Done |
| 4 | Cricket tools for AI assistants (MCP server) | AI engineering: tools, evaluation | Next |
| 5 | Cricket database in the browser | SQL, data engineering (DuckDB) | Planned |

## Reusing code in the next project

| Need | Use |
|---|---|
| Clean match data | `from cricket_data import load` |
| Untouched match files | `from cricket_data import raw_matches` |
| Team strength, ground effect, recent scoring level | `add_features(matches)` in `predictor.py` |
| Win chance for any chase situation | `solve()` and `calibrate()` in `chase.py` |
| Fantasy points for any player | `match_stats()` and `points()` in `fantasy.py` |
| The best choice under limits | `best_team()` in `fantasy.py` |
| Page look, colours, dark mode | `<link rel="stylesheet" href="style.css">` |

A new project follows the same four steps: a Python file that trains and tests, a page in `site/`, a test file, and a page in `docs/`.
