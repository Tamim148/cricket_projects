# 00. The shared data code

**File:** [cricket_data.py](../cricket_data.py). **Job:** turn a zip of raw match files into a clean Python list.

ML people often say most of the work is preparing data. This file is that work. Every project imports it, so a mistake here would spoil everything, and a fix here helps everything.

## What the raw data looks like

[Cricsheet](https://cricsheet.org/) gives one JSON file per match. Shortened, it looks like this:

```json
{
  "info": {
    "dates": ["2017-04-05"],
    "teams": ["Sunrisers Hyderabad", "Royal Challengers Bangalore"],
    "outcome": {"winner": "Sunrisers Hyderabad", "by": {"runs": 35}}
  },
  "innings": [
    {"team": "Sunrisers Hyderabad", "overs": [
      {"over": 0, "deliveries": [{"batter": "...", "bowler": "...", "runs": {"total": 1}}]}
    ]}
  ]
}
```

## Fixing names

```python
RENAMED = {
    "Delhi Daredevils": "Delhi Capitals",
```

Delhi Daredevils and Delhi Capitals are the same franchise. Without this table the model would think Delhi was a brand new team in 2019 and forget its history. Deccan Chargers and Sunrisers Hyderabad really are different franchises, so they stay separate.

`RENAMED.get(name, name)` means "look up the new name; if there isn't one, keep the old name".

## Counting wickets

```python
def wickets_in(ball):
    return sum(w["kind"] != "retired hurt" for w in ball.get("wickets", []))
```

- `ball.get("wickets", [])` gives the list of wickets, or an empty list if none fell.
- `w["kind"] != "retired hurt"` is `True` or `False`. Python counts `True` as 1, so `sum` counts the real wickets.
- A batter who retires hurt can come back, so it does not count as a wicket.

## The first innings, over by over

Inside `parse()`:

```python
    runs = wickets = 0
    by_over = [(0, 0)]
```

We start at 0 runs and 0 wickets. After each over we add the new total to `by_over`. So `by_over[10]` is the score after 10 completed overs, for example `(88, 2)`.

This also avoids a classic cricket bug. "19.4 overs" means 19 overs and 4 balls, not nineteen point four. We only count whole overs or whole balls, never decimals.

## The chase, ball by ball

`parse_chase()` stores the situation just **before** each ball.

```python
            is_legal = "wides" not in extras and "noballs" not in extras
```

A wide or no-ball gives a run but does not use up a ball, so we must know which balls are legal.

```python
                "left": (19 - over["over"]) * 6 + max(6 - legal, 1),
```

Balls left = all balls in the later overs, plus what remains of this over. Overs are numbered from 0, so the last over is 19. The `max(..., 1)` handles a rare umpiring slip, where an over ran to seven legal balls.

```python
            needed -= ball["runs"]["total"]
            lost += wickets_in(ball)
            legal += is_legal
```

These lines come **after** the ball is saved. The order matters: if we updated first, each row would already contain the result of the ball we want to predict. That is data leakage.

## Results and rain

```python
    full = len(innings) > 1 and outcome.get("method") is None and target.get("overs", 20) == 20
```

`full` is true only for a normal 20-over match. Rain-shortened matches (D/L method) have unusual targets and would teach the wrong lesson.

Each match has two result fields:

- `won`: 1 if the side batting first won, 0 if the chasing side won, `None` for a tie or no result. Project 1 uses this.
- `won_in_the_end`: the same, but a tie goes to the super over winner. Project 2 uses this. [Its notes explain why](02-chase-win-chance.md#mistakes-we-found-and-fixed).

## Loading everything

```python
        part = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(ZIP)                             # a failed download never clobbers good data
```

The download goes to a temporary file first and is renamed only once complete. If your internet drops halfway, the old good file is still there.

```python
    return sorted((parse(raw) for raw in raw_matches(refresh)), key=by_date)
```

`raw_matches` opens the zip and hands over one untouched match at a time. `parse` cleans each one, and `sorted` puts the oldest first. Every project depends on this order, because it must learn only from the past.

Project 3 needs details that `parse` throws away, such as who took each catch. It calls `raw_matches` itself instead of making `parse` do everything.

## How we know it is right

`test_chase.py` rebuilds every chase from the balls and checks that it ends with the result that really happened. All of them match.

## Try it

1. Run `.venv\Scripts\python`, then `from cricket_data import load; m = load()[-1]; print(m["bat"], m["by_over"])`. You should see the last IPL final.
2. Which ground has hosted the most matches? (Hint: `collections.Counter`.)
3. What share of balls in chases are sixes, for each season?
