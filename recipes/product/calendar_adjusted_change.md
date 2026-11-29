---
id: calendar_adjusted_change
title: How much of the change is just the calendar?
stage: 9
category: product
use_when: Comparing two periods (this April vs last April, this week vs last) when holidays, closures or weekday counts differ between them.
entry: calendar_adjusted_change
inputs:
  - daily: daily metric as a Series with a DatetimeIndex, with 0 on closed days
  - base: (start, end) dates of the earlier period, inclusive
  - current: (start, end) dates of the later period, inclusive
  - open_days: "how to count open days: 'active' counts days with a nonzero metric, or pass a dict {'base': n, 'current': n}"
returns: dict with totals, open days, per-day values, raw_change, per_day_change, calendar_effect (part of the raw change explained by the open-day count) and calendar_share
prechecks:
  - closed days are present as 0, not missing
requires: [pandas]
source: [general practice]
---
## Read it
If the later period had fewer open days, part of its drop is the calendar, not the business. The recipe rescales the later period to the earlier period's open-day count: `calendar_effect` is how much revenue that recovers, and `per_day_change` is what's left to explain. Easter, national holidays and month-end weekdays are the usual causes.

## Report as
"Revenue fell {raw:+.0%}, but the period had {d1} open days against {d0}; per open day the drop is {per_day:+.0%}. The calendar explains {share:.0%} of the fall."

## Common mistakes
- Explaining a holiday-driven drop with product causes.
- Forgetting that a holiday can pull orders forward (a spike before it) as well as remove a day.

## Code
```python
import pandas as pd


def calendar_adjusted_change(daily, base, current, open_days="active"):
    b = daily.loc[pd.Timestamp(base[0]):pd.Timestamp(base[1])]
    c = daily.loc[pd.Timestamp(current[0]):pd.Timestamp(current[1])]
    if open_days == "active":
        n0, n1 = int((b != 0).sum()), int((c != 0).sum())
    else:
        n0, n1 = int(open_days["base"]), int(open_days["current"])
    t0, t1 = float(b.sum()), float(c.sum())
    per0, per1 = t0 / n0, t1 / n1
    calendar_effect = per1 * n0 - t1  # what the later period would add with the earlier period's open days
    raw = t1 - t0
    return {"base_total": t0, "current_total": t1, "base_open_days": n0, "current_open_days": n1,
            "base_per_day": per0, "current_per_day": per1, "raw_change": raw / t0,
            "per_day_change": per1 / per0 - 1, "calendar_effect": float(-calendar_effect),
            "calendar_share": float(-calendar_effect / raw) if raw else float("nan")}
```
