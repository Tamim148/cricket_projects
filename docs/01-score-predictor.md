# 01. Score predictor

**Files:** [predictor.py](../predictor.py), [site/index.html](../site/index.html), [test_predictor.py](../test_predictor.py)

**Question:** a team is 88 for 2 after 10 overs. What will they finish on?

**What you learn:** linear regression, logistic regression, Elo ratings, making features, and testing honestly.

## The idea in one minute

Look at every past innings after 10 overs. For each one we know the runs, the wickets, and what happened next. Linear regression finds the formula that best links the two:

```
runs still to come = start + a × runs + b × wickets + c × recent scoring + d × ground effect
```

"Training" just means finding the best `start`, `a`, `b`, `c` and `d`. After 10 overs, `b` comes out near −7: each wicket lost costs about 7 runs. That matches cricket sense, which is a good sign.

We train 20 separate formulas, one for each number of completed overs, because a wicket after 3 overs is not worth the same as a wicket after 18.

## Walking through the code

### `History`: what we knew before the match

This class walks through the matches in date order and remembers things. The rule: **read the features first, then update.**

**Recent scoring.**

```python
        return float(np.mean(self.scores[-60:])) if self.scores else 160.0
```

`[-60:]` means the last 60 items. T20 scores have risen a lot (the recent average is 197), so the model must know which era it is in. Before any match has been seen, it guesses 160.

**Ground effect.**

```python
        return sum(dev) / (len(dev) + 10)             # shrunk towards 0 for rarely used grounds
```

`dev` lists how far each innings at this ground was above or below the average at the time. A normal average would divide by `len(dev)`. Adding 10 pulls the answer towards 0 when there are few matches. One freak 250 at a new ground should not make us believe it is a paradise for batters. This trick is called **shrinkage**.

**Team strength (Elo).** The same idea as chess ratings. Every team starts on 1500.

```python
            expected = 1 / (1 + 10 ** ((self.elo[chase] - self.elo[bat]) / 400))
            self.elo[bat] += 20 * (result - expected)
            self.elo[chase] -= 20 * (result - expected)
```

- `expected` is the chance of winning, judged by the ratings.
- `result` is 1 for a win, 0 for a loss and 0.5 for a tie.
- Beat a stronger team and `result - expected` is large, so you gain many points. Beat a weak team and you gain few.
- `20` sets how fast ratings move.

At the start of each season, ratings move a quarter of the way back to 1500, because auctions change the squads.

### `score_rows`: building the training table

```python
    alive = [m for m in matches if m["full"] and len(m["by_over"]) > over + 1 and m["by_over"][over][1] < 10]
    x = [[*m["by_over"][over], m["recent"], m["venue_effect"]] for m in alive]
```

- `alive` keeps innings that were still going after this over. You cannot learn "what happens next" from an innings that has ended.
- Each row of `x` is `[runs, wickets, recent scoring, ground effect]`.
- The target is the runs still to come: final score minus current score.

By habit, features are called `x` and the target is called `y`.

### `fit_win`: who will win?

```python
    model = make_pipeline(StandardScaler(), LogisticRegression())
```

- **Logistic regression** is linear regression's cousin for yes/no questions. It adds up the features, then squeezes the total into a chance between 0 and 1.
- **StandardScaler** puts features on a similar scale first, so none dominates just because its numbers are big.
- **make_pipeline** joins the two steps, so the same scaling is always applied.

### `backtest`: the most important function

```python
        train = [m for m in matches if m["season"] < season]
        test = [m for m in matches if m["season"] == season]
```

To predict 2015, train on 2008–2014. To predict 2016, train on 2008–2015. This is a **walk-forward test**. It copies real life, where you never have tomorrow's data.

Many beginner projects shuffle all matches randomly instead. Then the model trains on 2020 and gets tested on 2015, which looks better than it really is.

We also compare against two simple methods:

- **Current run rate:** keep scoring at the same speed.
- **League average finish:** add the usual number of runs for this stage.

If a model cannot beat simple methods, it has not learned anything useful.

### `export`: sending it to the web page

A trained linear model is only a few numbers, so we save them to `site/model.js`. The page multiplies and adds. That is why no server is needed.

```python
        low, high = np.quantile(errors[k]["model"], [0.1, 0.9])
```

This looks at how wrong the test predictions were and cuts off the worst 10% at each end. The middle 80% becomes the "likely range" on the page.

## Results

Average miss in runs, seasons 2011–2026:

| Overs completed | This model | League average finish | Current run rate |
|---|---|---|---|
| 0 | 24.8 | 24.8 | n/a |
| 5 | 20.4 | 21.6 | 32.7 |
| 10 | 16.3 | 18.0 | 23.2 |
| 15 | 10.9 | 11.9 | 14.9 |

Win prediction, before a ball is bowled (log loss, lower is better):

| Seasons | Model | Base rate |
|---|---|---|
| 2011–2018 | 0.680 | 0.689 |
| 2019–2026 | 0.697 | 0.690 |

**The score model works. The pre-match win model does not.** It looked good on the seasons used to choose its features, then lost on newer ones. That is overfitting, caught by an honest test. The page tells visitors this.

## What the tests check

- Names, ties and retired-hurt batters are handled correctly.
- **No leakage:** we change a match's result and delete everything after it. The features before that match must not change.
- The saved numbers give the same answer as scikit-learn.

## Talking about it in an interview

**"Tell me about this project."** I predict first-innings totals in the IPL from ball-by-ball data. After 10 overs it misses by 16.3 runs on average, against 18.0 for the league average and 23.2 for the run rate. I tested it season by season, training only on the past.

**"What went wrong?"** My pre-match win model beat the baseline up to 2018 and lost to it afterwards. I kept that result visible instead of hiding it.

**"Why linear regression and not something bigger?"** There are only about 1,200 innings, it is easy to explain, and it runs in the browser. I would try gradient boosting next and keep it only if it won the same test.

**"What would you improve?"** Add the players. The model does not know who is still to bat.

## Try it

1. In `recent()`, change 60 to 20, then to 200. Run `predictor.py`. Which gives the smallest miss?
2. Change the Elo speed from 20 to 40. Does the win model improve in **both** periods?
3. Add a feature to `score_rows`: runs scored in the last 3 overs. Does momentum help? (The page must send the same feature, so test in Python first.)
4. Harder: replace `LinearRegression` with `HistGradientBoostingRegressor` in `backtest`. Does it win?
