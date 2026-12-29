# 02. Chase win chance

**Files:** [chase.py](../chase.py), [site/chase.html](../site/chase.html), [site/chase-core.js](../site/chase-core.js), [test_chase.py](../test_chase.py)

**Question:** 60 needed from 30 balls, 5 wickets down. What is the chance of winning?

**What you learn:** predicting several categories at once, dynamic programming, calibration, and how to hunt down a model's mistakes.

This is the same family as WASP, the predictor shown on TV in New Zealand and elsewhere.

## The idea in three steps

**Step 1. Learn what one ball does.** From 139,874 real balls, learn the chance of a dot, a single, a four, a six, a wicket and so on, in any situation.

**Step 2. Work backwards.** With no balls left the answer is known: you got the runs or you did not. With 1 ball left, look at each thing that ball could do and average the known answers. With 2 balls left, average the 1-ball answers. Keep going back to 120 balls.

**Step 3. Correct it.** Compare old forecasts with what really happened, and fix any steady error.

### Step 2 by hand

You need 2 runs off the last ball. Suppose the chances are:

| Ball | Chance | Then you... | Adds |
|---|---|---|---|
| 2 or more runs | 30% | win (1.0) | 0.30 |
| 1 run | 40% | tie, super over (0.5) | 0.20 |
| Dot or wicket | 30% | lose (0) | 0 |

Win chance = 0.30 + 0.20 = **50%**. That is the entire trick, repeated for each of the 360,000 situations. (The real code also handles wides.)

Working backwards and storing each answer so you never compute it twice is called **dynamic programming**. Route finders and game-playing programs use it too.

## Walking through the code

### `OUTCOMES`: what a ball can do

```python
    ("Four", 4, 0, True), ("Six", 6, 0, True), ("Wicket", 0, 1, True),
```

Each entry holds: name, runs, wickets, and whether it uses up a ball. A wide has `False` in the last place. There are nine outcomes. Very rare ones, such as five runs, join the closest one.

### `features`: describing the situation

```python
    l, w, rate = left / 120, lost / 10, np.minimum(needed / left, 3)  # rate = runs needed per ball
```

- Dividing by 120 and by 10 puts everything on a scale of roughly 0 to 1.
- `np.minimum(..., 3)` caps the required rate at 3 a ball. Needing 5 a ball or 8 a ball, batters do the same thing: swing.

The function also returns squares (`l * l`) and products (`rate * w`). A linear model can only draw straight lines. Squares let it bend. Products let one thing depend on another: a high required rate means something different when you are 8 down.

### `fit`: learning step 1

```python
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(x, y)
```

The same logistic regression as project 1. Here `y` has nine possible values, so it returns nine chances that add up to 1. This is **multinomial** logistic regression, and the function that makes them add up to 1 is called **softmax**. The last layer of most neural networks that classify things does the same job.

### `solve`: working backwards

```python
    win = np.zeros((121, 11, MAX_NEEDED + 1))
    win[:, :, 0] = 1                                  # nothing left to get: won
    win[0, :, 1] = win[:, 10, 1] = 0.5                # scores level at the end: super over
```

`win[left, lost, needed]` is one big box of answers. We fill in the ones we know: needing 0 is a win, and needing 1 when the balls or wickets run out is a tie. Everything else at the end stays 0, a loss.

```python
    for left in range(1, 121):
```

Start with 1 ball left and go up to 120. When we reach 30 balls left, the answers for 29 are already there.

```python
        legal = sum(p[:, :, k] * win[left - 1, out:10 + out][:, after[k]]
                    for k, (_, _, out, uses_ball) in enumerate(OUTCOMES) if uses_ball)
```

In words: for each outcome, multiply its chance by the win chance of where it takes you, then add them up. `left - 1` is one ball fewer, `out` moves you down a wicket if one fell, and `after[k]` is the new number of runs needed.

```python
        for _ in range(6):                            # an extra leads back to this same ball, so repeat until settled
```

A wide does not use a ball, so the answer for 30 balls left depends partly on another answer for 30 balls left. We start with a rough answer and improve it six times. Wides are rare, so it settles almost at once.

### `predict_season` and `backtest`: testing honestly

The same walk-forward rule as project 1. To predict 2020, the ball model, the recent scoring level and the calibration all come from before 2020. `n_jobs=6` runs six seasons at the same time on different processor cores, which cuts the waiting.

### `calibrate`: learning from past mistakes

Before this step, the model was too gloomy about chases:

| Model said | Chasing side really won |
|---|---|
| 3% | 10% |
| 19% | 35% |
| 40% | 55% |
| 60% | 68% |
| 97% | 96% |

**Why?** Step 2 treats every ball as a separate roll of the dice. Real cricket is not like that. Some evenings the pitch is good and the batter is seeing it well, and those effects last for overs. The model cannot see that, so it gives up on teams too early.

```python
    z = np.log(p / (1 - p))
```

This turns a chance into **log-odds**, a scale where 50% is 0 and extreme chances spread out. It is the natural scale for stretching or shifting probabilities.

```python
    return np.stack(np.broadcast_arrays(z, z * ahead, ahead), -1)
```

`ahead` is large early in the chase and small near the end, so the correction can be different at each stage. A small logistic regression then learns how much to correct. It learns only from forecasts made in earlier seasons.

```python
    return np.where(left == 1, raw, corrected)        # one ball left: nothing further ahead to correct for
```

### The web page

`chase-core.js` is `solve()` written again in JavaScript. Your browser works out all the situations in about a fifth of a second. The page shows:

- **The calculator:** type any situation.
- **What the next ball could do:** step 1, made visible.
- **The map:** step 2, made visible. Every pixel is one situation.
- **The replays:** the 100 matches whose winner came closest to losing.
- **The calibration chart:** step 3, checked.

## Results

Log loss, lower is better:

| Seasons | This model | Before calibration | Simple logistic regression | Base rate |
|---|---|---|---|---|
| 2011–2018 | 0.436 | 0.483 | 0.440 | 0.691 |
| 2019–2026 | 0.407 | 0.430 | 0.412 | 0.691 |

After 10 overs, the side it favoured won 80% of 527 matches since 2019. Always picking the chasing side gets 53%.

**Be honest about the size of the win.** The big gain is over the base rate. The gain over simple logistic regression (0.005) is small, about the size you could get by luck. The better reason to use this model is that it can show *what each ball could do*, which the simple one cannot.

Nobody told the model which matches are famous. It still put Rinku Singh's finish at Ahmedabad in April 2023 first: 39 needed from 8 balls, below 1%.

## Mistakes we found and fixed

These make good interview stories, because they show how you think.

1. **The first version lost to a simple model.** Each single-ball prediction was accurate, but the win chances were too low. Fitting on all the data did not help, so the cause was the method and not a lack of data. Calibration fixed it.
2. **Ties were thrown away.** If a team needs 1 off the last ball and fails, the match is tied. Dropping ties meant that needing 1 looked like a certain win. Ties now go to the super over winner.
3. **7 needed off the last ball showed 30%.** A six only ties, so that was far too high. The correction was wrongly applied to the last ball, where there is no future to correct for. It now shows 14%.

None of these showed up clearly in the overall score. We found the last two by typing odd situations into the page and asking whether the answer made sense.

## What the tests check

- Every real chase, rebuilt ball by ball, ends with the true result.
- The last ball agrees with a sum done by hand.
- **Common sense:** needing more runs, losing wickets or having fewer balls must not help. Up to 1 percentage point of slack is allowed, because the smooth curves bend slightly the wrong way in situations that almost never happen.
- The JavaScript answers match the Python answers.

## Known limits

- It does not know the players. 20 off the last over is the same for Dhoni as for a tailender.
- It ignores the pitch, dew and weather. Matches shortened by rain are left out.
- The calculator assumes today's scoring level, the highest ever. For chases like 60 from 30 with 5 down, it was slightly hopeful in 2023–2026: it said 37% on average and teams won 32%, over 36 matches.

## Talking about it in an interview

**"Tell me about this project."** It gives the win chance at any point in an IPL chase. It learns what one ball does from 140,000 balls, then uses dynamic programming to work back from the last ball. When it says 70%, teams win about 70% of the time, checked on seasons it had not seen.

**"What was the hardest part?"** My first version lost to plain logistic regression. I checked each part and found the single-ball predictions were fine, but treating balls as independent made it too gloomy. A calibration step trained on past seasons fixed it.

**"How do you know it works?"** Walk-forward testing, a calibration chart, comparison with simpler models, and common-sense tests.

**"Is it much better than logistic regression?"** Only slightly. Its advantage is that it explains itself ball by ball.

## Try it

1. On the page, set 30 needed from 18 balls. Change wickets from 2 to 8. When does the chance fall fastest?
2. In `calibrate`, return `raw` straight away and run `chase.py`. Watch the calibration chart on the page drift off the line. Then undo it.
3. Remove `recent / 200` from `features` in Python and in `chase-core.js`. How much worse do the newest seasons get?
4. Harder: which bowlers move the win chance towards their side the most? Add up the change on every ball they bowl. This is called **win probability added**.
