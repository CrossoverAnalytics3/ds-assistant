---
id: growth_accounting
title: Where did the change in active users come from?
stage: 6
category: product
use_when: Active users (or customers) rose or fell and you need the flows behind the change (new, kept, won back, lost).
entry: growth_accounting
inputs:
  - df: activity rows (events, orders, sessions)
  - user_col: user ID column
  - time_col: timestamp column
  - freq: period length as a pandas period code ("M" month, "W" week, "D" day)
returns: DataFrame per period with active, new, retained, resurrected, churned, net_change, retention_rate (retained / last period's active) and quick_ratio ((new + resurrected) / churned)
prechecks:
  - the first period of the log counts everyone as new; drop it before reading trends
  - the last period is complete
requires: [pandas]
source: [general practice]
---
## Read it
Active users is a stock. It changes only through flows:

active this period = active last period + new + resurrected - churned

Two products can show the same flat line for opposite reasons: one keeps everyone and adds nobody, the other replaces a third of its users every month. The flat line hides which one you have. Flows also move before the stock does, so a rising churn flow is the early warning for a drop that shows up in the total a few periods later.

- `retention_rate`: share of last period's users who came back. The stock's leak.
- `quick_ratio`: users gained per user lost. Above 1 the stock grows; a ratio near 1 with large flows on both sides means growth is being bought and lost at the same speed.
- `resurrected`: seen before, absent last period, back now. A large share points at seasonal or occasional use, where "churned" is the wrong word for a quiet month.

## Report as
"{period}: {active:,} active ({net_change:+,}). We added {new:,} new and won back {resurrected:,}, and lost {churned:,}. Retention was {retention_rate:.0%} and the quick ratio {quick_ratio:.1f}."

## Common mistakes
- Explaining a change in the stock without the flows.
- Reading the first period's "new" count as growth: it's where the log starts.
- Using a period shorter than the product's natural rhythm. Monthly buyers look churned every week.

## Code
```python
import pandas as pd


def growth_accounting(df, user_col, time_col, freq="M"):
    periods = pd.to_datetime(df[time_col]).dt.to_period(freq)
    users = df.groupby(periods)[user_col].agg(set)
    seen, prev, rows = set(), set(), []
    for per in pd.period_range(periods.min(), periods.max(), freq=freq):
        cur = users.get(per, set())
        new = cur - seen
        retained = cur & prev
        resurrected = cur - prev - new
        churned = prev - cur
        rows.append({"period": per, "active": len(cur), "new": len(new), "retained": len(retained),
                     "resurrected": len(resurrected), "churned": len(churned),
                     "net_change": len(cur) - len(prev),
                     "retention_rate": len(retained) / len(prev) if prev else float("nan"),
                     "quick_ratio": (len(new) + len(resurrected)) / len(churned) if churned else float("nan")})
        seen |= cur
        prev = cur
    return pd.DataFrame(rows).set_index("period")
```

SQL version, monthly (SQLite dialect; a month with no activity at all is left out):

```sql
WITH m AS (
  SELECT DISTINCT user_id, strftime('%Y-%m', ts) AS month FROM events
),
f AS (
  SELECT user_id, MIN(month) AS first_month FROM m GROUP BY user_id
),
cur AS (
  SELECT m.month,
         COUNT(*) AS active,
         SUM(m.month = f.first_month) AS new,
         SUM(p.user_id IS NOT NULL) AS retained,
         SUM(m.month <> f.first_month AND p.user_id IS NULL) AS resurrected
  FROM m
  JOIN f ON f.user_id = m.user_id
  LEFT JOIN m AS p
    ON p.user_id = m.user_id
   AND p.month = strftime('%Y-%m', date(m.month || '-01', '-1 month'))
  GROUP BY m.month
),
gone AS (
  SELECT strftime('%Y-%m', date(p.month || '-01', '+1 month')) AS month, COUNT(*) AS churned
  FROM m AS p
  LEFT JOIN m AS n
    ON n.user_id = p.user_id
   AND n.month = strftime('%Y-%m', date(p.month || '-01', '+1 month'))
  WHERE n.user_id IS NULL
  GROUP BY 1
)
SELECT cur.month, active, new, retained, resurrected, COALESCE(gone.churned, 0) AS churned
FROM cur LEFT JOIN gone ON gone.month = cur.month
ORDER BY cur.month;
```
