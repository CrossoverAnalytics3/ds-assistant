---
id: metric_anomaly_flag
title: Is today's number actually unusual?
stage: 9
category: product
use_when: A metric moved and someone asks whether it's real. Also for daily monitoring of key metrics.
entry: metric_anomaly_flag
inputs:
  - series: daily metric with a DatetimeIndex
  - season_length: periods in the cycle (7 for a weekly pattern in daily data)
  - n_cycles: how many past cycles form the expected value (same weekday over the last n weeks)
  - z_flag: robust z-score beyond which a day is flagged
returns: DataFrame with actual, expected, deviation, robust_z, flagged (rows without enough history have no expected value)
prechecks:
  - holidays and known events listed separately, so flags can be explained
requires: [numpy, pandas]
source: [general practice]
---
## Read it
Each day is compared with the median of the same weekday over the previous few weeks, which removes the weekly cycle. The deviation is scaled by its typical size (the median absolute deviation over the whole history), so one wild day doesn't hide the next. A |z| above 3 is unusual; below 2 is normal noise and needs no explanation.

Before searching for a cause, rule out the boring ones: a holiday, a logging change, a partial day.

## Report as
"{date}: {metric} was {actual:,.0f} against an expected {expected:,.0f} ({dev:+.0%}, z={z:.1f}), well outside normal day-to-day noise."

## Common mistakes
- Comparing with yesterday (Monday vs Sunday is not a drop).
- Explaining every wiggle; most are noise.

## Code
```python
import numpy as np
import pandas as pd


def metric_anomaly_flag(series, season_length=7, n_cycles=4, z_flag=3.0):
    s = series.astype(float)
    lagged = pd.concat([s.shift(season_length * k) for k in range(1, n_cycles + 1)], axis=1)
    expected = lagged.median(axis=1, skipna=False)
    dev = s - expected
    mad = np.nanmedian(np.abs(dev - np.nanmedian(dev))) * 1.4826
    z = dev / mad if mad > 0 else dev * np.nan
    return pd.DataFrame({"actual": s, "expected": expected, "deviation": dev / expected,
                         "robust_z": z, "flagged": z.abs() > z_flag})
```
