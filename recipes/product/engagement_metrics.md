---
id: engagement_metrics
title: How many people use the product, and how often?
stage: 6
category: product
use_when: Any product with an activity log (logins, sessions, orders). The first numbers a product team asks for.
entry: engagement_metrics
inputs:
  - events: activity log, one row per event
  - user_col: user ID column
  - time_col: event timestamp column
returns: DataFrame indexed by calendar day with dau, wau (7-day), mau (28-day) and stickiness (dau / mau); the first 27 days have no full 28-day window, so mau and stickiness are NaN there
prechecks:
  - bots, test accounts and internal users removed (they inflate every number here)
requires: [numpy, pandas]
source: [general practice]
---
## Read it
DAU, WAU and MAU count distinct users active on the day, in the last 7 days and in the last 28 days. Stickiness (DAU / MAU) is the share of the month's users who show up on a typical day: around 0.5 means a daily habit, while low single digits fits a product people visit occasionally (shopping, travel). Compare a product with itself over time, not with a different kind of product.

28-day windows are common because they hold exactly 4 of each weekday, so the weekly cycle doesn't distort the number. Calendar months don't.

## Report as
"{dau:,.0f} people use the product on a typical day, out of {mau:,.0f} in the last 28 days (stickiness {stickiness:.0%})."

## Common mistakes
- Comparing MAU across months of different lengths.
- Reading a DAU drop on a holiday as a product problem (check last year, or metric_anomaly_flag).
- Counting events instead of distinct users.

## SQL (SQLite)
Same numbers from a table `events(user_id, ts)`. This version only reports days that have activity.

```sql
WITH user_days AS (SELECT DISTINCT user_id, date(ts) AS day FROM events),
days AS (SELECT DISTINCT day FROM user_days)
SELECT d.day,
       COUNT(DISTINCT CASE WHEN ud.day = d.day THEN ud.user_id END) AS dau,
       COUNT(DISTINCT CASE WHEN ud.day > date(d.day, '-7 days') THEN ud.user_id END) AS wau,
       COUNT(DISTINCT ud.user_id) AS mau
FROM days d
JOIN user_days ud ON ud.day > date(d.day, '-28 days') AND ud.day <= d.day
GROUP BY d.day
ORDER BY d.day;
```

## Code
```python
import numpy as np
import pandas as pd


def engagement_metrics(events, user_col, time_col):
    d = pd.DataFrame({"u": events[user_col].values,
                      "day": pd.to_datetime(events[time_col]).dt.normalize().values}).drop_duplicates()
    calendar = pd.date_range(d["day"].min(), d["day"].max(), freq="D")

    def rolling_unique(window):
        # each active user-day counts toward the `window` days that end on or after it
        off = np.repeat(np.arange(window), len(d)).astype("timedelta64[D]")
        spread = pd.DataFrame({"day": np.tile(d["day"].values, window) + off,
                               "u": np.tile(d["u"].values, window)}).drop_duplicates()
        out = spread.groupby("day").size().reindex(calendar, fill_value=0).astype(float)
        out.iloc[: window - 1] = np.nan  # incomplete windows at the start
        return out

    dau = d.groupby("day").size().reindex(calendar, fill_value=0).astype(float)
    out = pd.DataFrame({"dau": dau, "wau": rolling_unique(7), "mau": rolling_unique(28)})
    out["stickiness"] = out["dau"] / out["mau"]
    out.index.name = "day"
    return out
```
