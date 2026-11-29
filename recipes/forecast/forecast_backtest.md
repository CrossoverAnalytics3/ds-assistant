---
id: forecast_backtest
title: Backtest a forecast on rolling origins
stage: 5
category: forecast
use_when: Choosing between forecast methods, and reporting expected error. Required before any forecast goes to the business.
entry: forecast_backtest
inputs:
  - series: pandas Series with a DatetimeIndex
  - forecast_fn: "function (train_series, horizon) -> array-like of horizon forecasts"
  - horizon: periods ahead per fold (match the business decision, e.g. 3 months)
  - n_folds: number of rolling origins
  - season_length: season used for the MASE scale (1 if none)
returns: dict with folds (per-fold errors), mae, rmse, mape (zeros skipped), mase
prechecks:
  - forecast_fn only sees data before each origin
requires: [numpy, pandas]
source: [general practice]
---
## Read it
Each fold trains on everything before an origin and forecasts the next `horizon` periods. MASE below 1 beats the seasonal naive baseline; above 1 loses to it. MAPE is easy to say but explodes near zero, so lead with MAE in business units.

## Report as
"Over {n_folds} backtests, the forecast misses by {mae:,.0f} {units} per period ({mape:.0%} MAPE), {mase:.2f}x the baseline error."

## Common mistakes
- One train/test split for a forecast (one lucky window).
- Letting the model see the fold's future when choosing its settings.

## Code
```python
import numpy as np
import pandas as pd


def forecast_backtest(series, forecast_fn, horizon, n_folds=4, season_length=1):
    y = series.to_numpy(float)
    first_origin = len(y) - horizon * n_folds
    if first_origin <= max(season_length, 2):
        raise ValueError("series too short for this many folds")
    rows, all_err, all_act = [], [], []
    for f in range(n_folds):
        origin = first_origin + f * horizon
        train, actual = series.iloc[:origin], y[origin:origin + horizon]
        pred = np.asarray(forecast_fn(train, horizon), float)[:len(actual)]
        err = actual - pred
        tr = train.to_numpy(float)
        scale = np.mean(np.abs(tr[season_length:] - tr[:-season_length]))
        rows.append({"origin": series.index[origin], "mae": np.mean(np.abs(err)),
                     "mase": np.mean(np.abs(err)) / scale if scale > 0 else np.nan})
        all_err.extend(err)
        all_act.extend(actual)
    err, act = np.array(all_err), np.array(all_act)
    nz = act != 0
    folds = pd.DataFrame(rows)
    return {"folds": folds, "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape": float(np.mean(np.abs(err[nz] / act[nz]))) if nz.any() else float("nan"),
            "mase": float(folds["mase"].mean())}
```
