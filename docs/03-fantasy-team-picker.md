# 03. Fantasy team picker

**Files:** [fantasy.py](../fantasy.py), [site/fantasy.html](../site/fantasy.html), [test_fantasy.py](../test_fantasy.py)

**Question:** 24 players, 100 credits, 11 places. Which team should you pick, and who should be captain?

**What you learn:** optimisation with integer linear programming, predicting very noisy things, and turning a weak prediction into a better decision.

Projects 1 and 2 answer "what will happen?". This one answers "so what should I do?". Businesses pay for the second question: which trucks go where, which staff work when, which ads to buy.

## The idea in three steps

**Step 1. Score the past.** Work out the fantasy points every player really earned in every match, from the raw balls.

**Step 2. Predict.** Guess each player's points for a match using only earlier matches.

**Step 3. Choose.** Find the legal team with the highest total prediction.

### Why step 3 is hard

Why not take the 11 best players? Because you cannot afford them. In all 541 test matches since 2019, the 11 best predicted players cost more than 100 credits.

So you must trade: drop a star to afford two good players. Picking 11 from 24 gives about 2.5 million teams, before choosing a captain. A computer could try them all for one match, but not for a thousand matches, and not for bigger problems.

## Walking through the code

### `match_stats` and `points`: step 1

`match_stats` walks through every ball and counts what each player did. A few details matter:

```python
                batter["faced"] += "wides" not in extras
```

A wide does not count as a ball faced. A no-ball does.

```python
                    names = [f["name"] for f in wicket.get("fielders", []) if "name" in f and not f.get("substitute")]
```

Substitute fielders earn nothing, so they are left out.

`points` then applies [Dream11's published T20 points](https://dream11.com/games/how-to-play). It returns batting, bowling and fielding separately.

```python
    return next((bonus for least, bonus in steps if value >= least), 0)
```

`highest` finds a milestone bonus. The steps go from big to small, and `next` takes the first one reached. So 60 runs earns the bonus for 50, not the ones for 50 and 25 together. Dream11 states this rule only for centuries. We assume it for the others too, because otherwise a 75 would earn a bigger bonus than a 100.

### `find_roles`: who is a bowler?

Cricsheet does not list roles, so we work them out. Someone who bowls 6 or more balls a match is a bowler. If they also face 5 or more, they are an all-rounder. Anyone else who has made a stumping is a keeper.

This looks at whole careers, including later matches. That is a small shortcut: a player's role is public knowledge before a match, so it gives away almost nothing about the result.

### `Records.features`: step 2

Each player gets three numbers:

```python
        career = (past.sum() + 8 * usual) / (len(past) + 8)  # pulled towards usual for newcomers
```

**Career average**, with the shrinkage trick from [project 1](01-score-predictor.md). It is as if every player starts with 8 ordinary matches. A newcomer who scores 150 on debut is not yet treated as the best player in the league.

```python
        weight = 0.85 ** np.arange(len(past))[::-1]         # latest match counts most
```

**Recent form.** The last match has weight 1, the one before 0.85, then 0.72, and so on. This is an **exponentially weighted average**. It is common in finance and in monitoring systems.

**Usual points** for that role.

Then plain linear regression combines them. It learns to trust career average (0.46) and recent form (0.41) about equally.

We also tried 15 features and a stronger model, gradient boosting. On the seasons used for choosing, neither was clearly better, so we kept the simple one.

### `best_team`: step 3

This is **integer linear programming** (ILP). You describe the problem, and a solver finds the best answer. There are three parts.

**1. Decisions.** For each player, three yes/no questions: picked? captain? vice-captain?

```python
    picked, captain, vice = np.split(np.eye(3 * n), 3)
```

With 24 players that is 72 decisions, each 0 or 1. `np.eye` makes a grid with 1s down the diagonal. So `picked[4]` is a row that is 1 only at "is player 4 picked?". We build rules by adding such rows together.

**2. Rules.** Each is a sum with a lowest and highest allowed value.

```python
    rule(picked.sum(0), RULES["players"], RULES["players"])
```

"The number of picked players is at least 11 and at most 11."

```python
    rule(np.array([p["price"] for p in players]) @ picked, 0, RULES["budget"])
```

"Add up price × picked. The total is between 0 and 100."

```python
        rule(captain[i] + vice[i] - picked[i], -np.inf, 0)
```

The cleverest one. For each player, `captain + vice − picked` must be 0 or less.

| Captain | Vice | Picked | Sum | Allowed? |
|---|---|---|---|---|
| 1 | 0 | 1 | 0 | Yes |
| 1 | 0 | 0 | 1 | No: captain must be in the team |
| 1 | 1 | 1 | 1 | No: one person cannot do both jobs |

One line of arithmetic covers both rules. Turning rules into sums like this is the real skill in ILP.

**3. The goal.**

```python
    worth = values @ (picked + (RULES["captain"] - 1) * captain + (RULES["vice"] - 1) * vice)
```

Every picked player counts once, the captain counts once more, and the vice-captain half more. The solver finds the choice with the most. It uses **branch and bound**: it rules out huge groups of teams at once by proving that none of them can beat the best one found so far. So the answer is truly the best, not just a good guess.

### `greedy_team`: the simple rival

It takes the best player who still fits, again and again. It never looks back, so it can spend too much early and fill up with weak players. Comparing against it shows what the optimiser is worth.

## Results

Average team points, tested season by season:

| How the team was picked | 2011–2018 | 2019–2026 |
|---|---|---|
| Best possible, knowing the result | 1113 | 1178 |
| **This model** | **713** | **729** |
| Recent form, with the optimiser | 711 | 725 |
| This model, without the optimiser | 682 | 709 |
| Most expensive players | 688 | 706 |
| Random legal team | 629 | 660 |

**What this says, honestly:**

- **One player in one match is mostly luck.** The model explains only about 4% of the differences between players' scores. Nobody can do this well: a great batter can get out first ball.
- **Small edges add up.** Even so, over 541 matches its teams averaged 23 points more than the most expensive ones.
- **The optimiser matters more than the ML.** It adds about 19 points. The trained model adds only about 4 over simple recent form, which could be luck.
- It beats the most expensive team in 55% of matches. That is an edge, not a money machine.

## What the tests check

- McCullum's 158 and Rashid Khan's 3 for 37 give the points worked out by hand.
- **The optimiser is truly optimal.** On small examples we try every possible team and check that it finds the same best score.
- No leakage: changing a match does not change that match's features or prices.
- Every team on the web page is legal.

## Known limits

- **Prices are ours.** Dream11's are not published anywhere free, so we set them from each player's record.
- The limits on players per team and per role are the classic contest rules. Real contests may differ.
- The player list includes impact substitutes who took part. Before a real match you would not be sure of them.
- It ignores the pitch, the opposition, batting order changes and injuries.

Paid fantasy contests are banned in India under the Online Gaming Act of 2025, and Dream11 is now free to play. This project is about optimisation, not betting.

## Talking about it in an interview

**"Tell me about this project."** I predict fantasy points for each IPL player, then use integer linear programming to pick the best legal team under a budget. Over 541 matches it averaged 729 points, against 706 for simply buying the most expensive players.

**"Your model only explains 4%. Isn't that bad?"** Single-match scores are mostly luck, so I measured the decision and not just the prediction. A weak signal, used well across 11 picks, still wins on average.

**"What surprised you?"** The optimiser added more than the machine learning did. If I had not tested each part alone, I would have given the model the credit.

**"Where else does this apply?"** Any time you choose under limits: staff rotas, delivery routes, stock, advertising budgets.

## Try it

1. Change the budget in `RULES` from 100 to 90, then 110. How does the gap between `model` and `greedy` change?
2. In `best_team`, add a rule: at least 4 players from each side. (One line, using `rule`.)
3. Change 0.85 in `Records.features` to 0.95, then 0.6. Does form help more when it has a longer memory?
4. Harder: also return the **second** best team. Hint: add a rule that the 11 players just chosen may not all appear together again.
