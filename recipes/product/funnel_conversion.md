---
id: funnel_conversion
title: Where do users drop out of a flow?
stage: 6
category: product
use_when: A flow with ordered steps (view -> cart -> checkout -> purchase, or signup -> onboarding -> first post).
entry: funnel_conversion
inputs:
  - events: event log with user, step name and timestamp
  - user_col: user ID column
  - step_col: column holding the step name
  - time_col: event timestamp column
  - steps: ordered list of step names
  - window_hours: hours from the first step within which later steps must happen, or None for no limit
  - segment_col: column to split the funnel by (taken from the user's first-step event), or None
returns: DataFrame with users reaching each step, conversion from the previous step and from the start (per segment when given)
prechecks:
  - step names are consistent (one event name per step)
requires: [pandas]
source: [general practice]
---
## Read it
A user counts at step k only if they did step k at or after reaching step k-1, so out-of-order events don't inflate later steps. The step with the lowest conversion from the previous step is where to look first; segment splits show whether one platform or channel drives the loss.

The window matters: a 1-hour window measures a single session, a 7-day window measures intent. Pick it from the product question, and say which one you used.

## Report as
"Of {start:,} users who {first_step}, {end_share:.0%} {last_step}. The biggest loss is {from_step} to {to_step}: only {rate:.0%} continue."

## Common mistakes
- Counting step events without checking order, so users who purchased before viewing still count.
- Comparing funnels with different windows.
- Treating a funnel drop as the cause without testing (a change to the step is a hypothesis for an experiment).

## SQL (SQLite)
A 3-step version on `events(user_id, step, ts)`, no time window:

```sql
WITH s1 AS (SELECT user_id, MIN(ts) AS t1 FROM events WHERE step = 'view' GROUP BY user_id),
s2 AS (SELECT s1.user_id, MIN(e.ts) AS t2 FROM s1
       JOIN events e ON e.user_id = s1.user_id AND e.step = 'cart' AND e.ts >= s1.t1
       GROUP BY s1.user_id),
s3 AS (SELECT s2.user_id, MIN(e.ts) AS t3 FROM s2
       JOIN events e ON e.user_id = s2.user_id AND e.step = 'purchase' AND e.ts >= s2.t2
       GROUP BY s2.user_id)
SELECT (SELECT COUNT(*) FROM s1) AS step_1,
       (SELECT COUNT(*) FROM s2) AS step_2,
       (SELECT COUNT(*) FROM s3) AS step_3;
```

## Code
```python
import pandas as pd


def funnel_conversion(events, user_col, step_col, time_col, steps, window_hours=None, segment_col=None):
    e = events.assign(_t=pd.to_datetime(events[time_col]))
    first = e[e[step_col] == steps[0]].sort_values("_t").groupby(user_col, as_index=False).first()
    reached = first[[user_col, "_t"] + ([segment_col] if segment_col else [])].rename(columns={"_t": "_prev"})
    reached["_start"] = reached["_prev"]
    counts = [reached]
    for step in steps[1:]:
        cand = e.loc[e[step_col] == step, [user_col, "_t"]].merge(reached, on=user_col)
        cand = cand[cand["_t"] >= cand["_prev"]]
        if window_hours is not None:
            cand = cand[cand["_t"] <= cand["_start"] + pd.Timedelta(hours=window_hours)]
        nxt = cand.groupby(user_col, as_index=False)["_t"].min().rename(columns={"_t": "_prev"})
        reached = nxt.merge(reached.drop(columns="_prev"), on=user_col)
        counts.append(reached)

    def table(frames):
        n = [len(f) for f in frames]
        return pd.DataFrame({"step": steps, "users": n,
                             "from_previous": [1.0] + [b / a if a else float("nan") for a, b in zip(n, n[1:])],
                             "from_start": [x / n[0] if n[0] else float("nan") for x in n]})

    if segment_col is None:
        return table(counts)
    segs = counts[0][segment_col].dropna().unique()
    return pd.concat({s: table([f[f[segment_col] == s] for f in counts]) for s in segs}, names=["segment"])
```
