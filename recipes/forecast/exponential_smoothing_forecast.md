---
id: exponential_smoothing_forecast
title: Holt-Winters forecast with trend and season
stage: 4
category: forecast
use_when: A single series with a level, maybe a trend, maybe a season (monthly sales, weekly tickets).
entry: exponential_smoothing_forecast
inputs:
  - series: pandas Series with a DatetimeIndex at a regular frequency
  - horizon: number of periods to forecast
  - season_length: periods per season, or None for no season
  - trend: add, mul or None
  - seasonal: add (season swings stay the same size) or mul (swings grow with the level)
  - damped: damp the trend so it flattens over long horizons
returns: dict with forecast (Series), fitted model, aic
prechecks:
  - at least two full seasons of history when seasonal
  - no missing periods
requires: [pandas, statsmodels]
source: [general practice]
---
## Read it
Damped trends are the safer default for business series; undamped trends shoot off over long horizons. Use `mul` seasonality when December's spike grows as sales grow. Judge it with forecast_backtest against the seasonal naive baseline, not by AIC alone.

## Report as
"Next {horizon} periods: {total:,.0f} {units} expected, damped trend with a {season_length}-period season."

## Common mistakes
- Fitting a season with less than two full cycles of history.
- Multiplicative season on a series with zeros.

## Code
```python
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def exponential_smoothing_forecast(series, horizon, season_length=None, trend="add",
                                   seasonal="add", damped=True):
    model = ExponentialSmoothing(
        series, trend=trend, damped_trend=damped if trend else False,
        seasonal=seasonal if season_length else None,
        seasonal_periods=season_length if season_length else None,
        initialization_method="estimated",
    ).fit()
    return {"forecast": model.forecast(horizon).rename("forecast"), "model": model,
            "aic": float(model.aic)}
```
