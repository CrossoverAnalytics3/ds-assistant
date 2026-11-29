---
id: seasonal_naive_forecast
title: The forecast every model must beat
stage: 4
category: forecast
use_when: Every forecasting task, first. It's the baseline.
entry: seasonal_naive_forecast
inputs:
  - series: pandas Series with a DatetimeIndex at a regular frequency
  - horizon: number of periods to forecast
  - season_length: periods per season (12 for monthly with a yearly cycle, 7 for daily with a weekly cycle, 1 for no season)
returns: pandas Series of forecasts indexed by future dates
prechecks:
  - series has no missing periods (time_coverage)
requires: [numpy, pandas]
source: [general practice]
---
## Read it
"Same as last season." It's often surprisingly hard to beat. If a fancier model can't beat it in forecast_backtest, ship the baseline.

## Report as
"The baseline (repeat last {season_length} periods) misses by {mae:.0f} {units} on average."

## Common mistakes
- Comparing a model to nothing, or to a straight-line average, instead of this.

## Code
```python
import numpy as np
import pandas as pd


def seasonal_naive_forecast(series, horizon, season_length=1):
    if len(series) < season_length:
        raise ValueError("series is shorter than one season")
    last = series.to_numpy()[-season_length:]
    values = np.resize(last, horizon)
    freq = series.index.freq or pd.infer_freq(series.index)
    idx = pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    return pd.Series(values, index=idx, name="forecast")
```
