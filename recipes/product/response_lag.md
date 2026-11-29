---
id: response_lag
title: How long before a change shows up in the metric?
stage: 9
category: product
use_when: You suspect a driver (marketing spend, signups, a price, support wait time) moves a metric with a delay, and need the delay before judging whether a change "worked".
entry: response_lag
inputs:
  - driver: the suspected cause, as a series indexed by date
  - metric: the outcome series, on the same dates
  - max_lag: longest delay to test, in periods
  - season_length: periods in the repeating cycle (7 for daily data with a weekly pattern), or None
  - alpha: false-alarm rate across all lags tested
returns: dict with lag (periods the metric trails the driver), correlation at that lag, significant (True when it clears a threshold corrected for testing every lag), threshold, n and table (correlation per lag)
prechecks:
  - both series are complete over the same dates, with no partial last period
  - at least 50 periods, and several times max_lag
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
Systems answer late. Signups this week become active users next week and revenue next month. Judge a change before its delay has passed and you'll call a working fix a failure, then push harder and overshoot.

The card compares changes in the driver with changes in the metric 0, 1, 2 ... periods later, and reports the delay where they line up best. It works on changes (this period minus the last, or minus the same point in the last cycle) because two series that both trend upward correlate at every lag, which says nothing.

`significant` uses a threshold corrected for the number of lags tried. With 30 lags, a few will look strong by luck.

A lag found here is a hint about timing. It shows the driver's moves tend to come first; a third factor that hits both series with different delays would look the same. Confirm with an experiment or a dated intervention (Stage 7 or 8).

## Report as
"Changes in {driver} line up best with changes in {metric} {lag} periods later (correlation {correlation:.2f}, {significant / not significant} after correcting for {max_lag + 1} lags tested). Judge the next change no sooner than {lag} periods after it ships."

## Common mistakes
- Correlating the raw series. Shared trend and shared weekly pattern produce high correlations at every lag.
- Reading the first weekly result after a launch when the measured delay is three weeks.
- Reporting the best lag without the correction for having tried many.

## Code
```python
import numpy as np
import pandas as pd
from scipy.stats import norm


def response_lag(driver, metric, max_lag=30, season_length=None, alpha=0.05):
    d = pd.concat([pd.Series(driver), pd.Series(metric)], axis=1, keys=["driver", "metric"]).dropna()
    d = d.diff(season_length or 1).dropna()
    n = len(d)
    if n < 3 * (max_lag + 1):
        raise ValueError(f"only {n} usable periods for max_lag={max_lag}; shorten max_lag or add history")
    table = pd.Series({k: d["driver"].shift(k).corr(d["metric"]) for k in range(max_lag + 1)},
                      name="correlation")
    table.index.name = "lag"
    lag = int(table.abs().idxmax())
    threshold = float(norm.ppf(1 - alpha / (2 * (max_lag + 1))) / np.sqrt(n - lag))
    return {"lag": lag, "correlation": float(table[lag]), "significant": bool(abs(table[lag]) > threshold),
            "threshold": threshold, "n": n, "table": table}
```
