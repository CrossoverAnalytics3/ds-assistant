---
id: retention_curve
title: How many users come back after day N?
stage: 6
category: product
use_when: Any product where coming back matters (apps, games, subscriptions). Day 1, 7 and 30 retention are standard checkpoints.
entry: retention_curve
inputs:
  - events: activity log
  - user_col: user ID column
  - time_col: event timestamp column
  - days: list of day offsets N to measure
  - kind: classic (active exactly on day N after the first day) or unbounded (active on day N or later)
returns: DataFrame per N with eligible users, retained users, rate and a 95% Wilson interval
prechecks:
  - the log covers each user from their true first day (users first seen on the log's first day may be older users)
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
Only users whose day N has already happened count in the denominator (`eligible`), so recent sign-ups don't drag the rate down. Classic retention is the strict, standard definition; unbounded is always higher and answers "did they ever come back after N days".

A curve that flattens is the healthy shape: some users stay for good. A curve still falling at day 30 means the product hasn't found a lasting habit yet.

## Report as
"{d1:.0%} of new users come back the next day and {d7:.0%} on day 7 (classic definition, {eligible:,} eligible users)."

## Common mistakes
- Including users whose day N is still in the future.
- Mixing classic and unbounded numbers in one chart.
- Calling the first day of the log every user's start day.

## SQL (SQLite)
Classic day-7 retention on `events(user_id, ts)`:

```sql
WITH ud AS (SELECT DISTINCT user_id, date(ts) AS day FROM events),
first_day AS (SELECT user_id, MIN(day) AS d0 FROM ud GROUP BY user_id),
last_day AS (SELECT MAX(day) AS dmax FROM ud)
SELECT 7 AS n,
       SUM(CASE WHEN date(f.d0, '+7 days') <= l.dmax THEN 1 ELSE 0 END) AS eligible,
       SUM(CASE WHEN EXISTS (SELECT 1 FROM ud WHERE ud.user_id = f.user_id
                                              AND ud.day = date(f.d0, '+7 days'))
                THEN 1 ELSE 0 END) AS retained
FROM first_day f, last_day l;
```

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def retention_curve(events, user_col, time_col, days=(1, 7, 14, 30), kind="classic"):
    d = pd.DataFrame({"u": events[user_col].values,
                      "day": pd.to_datetime(events[time_col]).dt.normalize().values}).drop_duplicates()
    d["d0"] = d.groupby("u")["day"].transform("min")
    d["age"] = (d["day"] - d["d0"]).dt.days
    last = d["day"].max()
    first = d.groupby("u")["d0"].first()
    z = stats.norm.ppf(0.975)
    rows = []
    for n in days:
        eligible = first.index[first + pd.Timedelta(days=n) <= last]
        sub = d[d["u"].isin(eligible)]
        hit = sub[sub["age"] == n] if kind == "classic" else sub[sub["age"] >= n]
        k, m = hit["u"].nunique(), len(eligible)
        p = k / m if m else float("nan")
        half = z * np.sqrt(p * (1 - p) / m + z ** 2 / (4 * m ** 2)) / (1 + z ** 2 / m) if m else float("nan")
        centre = (p + z ** 2 / (2 * m)) / (1 + z ** 2 / m) if m else float("nan")
        rows.append({"day": n, "eligible": m, "retained": k, "rate": p,
                     "ci_low": centre - half, "ci_high": centre + half})
    return pd.DataFrame(rows).set_index("day")
```
