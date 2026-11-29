---
id: goal_from_forecast
title: What goal should we set for next quarter?
stage: 6
category: product
use_when: Setting a target for a product metric. A goal means something only next to what would happen without the team's work.
entry: goal_from_forecast
inputs:
  - series: daily (or weekly) metric with a DatetimeIndex at a regular frequency
  - horizon: periods in the goal window (e.g. 90 days)
  - season_length: seasonal cycle (7 for daily data with a weekly pattern)
  - target_lift: proposed lift over the baseline forecast, e.g. 0.05 for +5%
  - n_sims: simulated futures
  - seed: random seed
  - method: yoy (same period last year x recent growth), ets (exponential smoothing on the recent pattern), or auto (yoy when there's a full year plus the growth window of history)
  - growth_window: periods used to measure recent year-over-year growth (yoy method)
  - n_growth_blocks: blocks the growth window is split into to measure how much growth varies (yoy method)
returns: dict with baseline total (P10, P50, P90 of the summed horizon), target, prob_baseline_reaches_target, method used, and a warning when the fitted range doesn't make sense
prechecks:
  - at least two full seasonal cycles of history
  - known one-off events (outages, promotions) marked or removed
requires: [numpy, pandas, statsmodels]
source: [general practice]
---
## Read it
Two baselines:
- **yoy** (the default when a year of history exists): last year's same period, scaled by the year-over-year growth of the most recent `growth_window` periods. Its range comes from how much that growth varied across blocks of the window. It carries yearly peaks (holiday season, summer) that a short-memory model can't see.
- **ets**: a damped-trend exponential smoothing model with the `season_length` cycle, simulated many times. Use it for young products without a full year of history.

On Online Retail II, the ets baseline for September to November 2011 came out at 1.13M (with a range dipping below zero) against an actual 3.08M, because it can't see the Q4 peak; same-period-last-year landed within 4%. That's why yoy is now the default, and why the recipe warns when a simulated range includes negative totals. If the baseline alone reaches the target in 40% of futures, a "+5%" goal is partly luck. Good goals sit well above the P50 baseline (the team must do something) but inside a range the levers can plausibly move.

## Report as
"Without new work we expect {p50:,.0f} next quarter (80% range {p10:,.0f} to {p90:,.0f}). A +{lift:.0%} goal means {target:,.0f}; the baseline gets there alone in {prob:.0%} of simulated futures."

## Common mistakes
- Setting a goal as "+X% over last quarter" when seasonality alone moves the metric that much.
- Reporting one forecast number without its range.
- Using a weekly-pattern model for a business with a big yearly peak.

## Code
```python
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _yoy(series, horizon, n_sims, seed, growth_window, n_growth_blocks):
    freq = series.index.freq or pd.infer_freq(series.index)
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    last_year = series.reindex(future - pd.DateOffset(years=1))
    recent = series.iloc[-growth_window:]
    prior = series.reindex(recent.index - pd.DateOffset(years=1))
    if last_year.isna().any() or prior.isna().any():
        raise ValueError("yoy needs a full year of history before the growth window and the horizon")
    blocks = np.array_split(np.arange(growth_window), n_growth_blocks)
    block_growth = [np.log(recent.iloc[b].sum() / prior.iloc[b].sum()) for b in blocks]
    growth = np.log(recent.sum() / prior.sum())
    spread = float(np.std(block_growth, ddof=1))
    totals = last_year.sum() * np.exp(growth + np.random.default_rng(seed).normal(0, spread, n_sims))
    return totals, float(last_year.sum() * np.exp(growth))


def _ets(series, horizon, season_length, n_sims, seed):
    model = ExponentialSmoothing(series, trend="add", damped_trend=True, seasonal="add",
                                 seasonal_periods=season_length, initialization_method="estimated").fit()
    try:  # newer statsmodels renamed random_state to rng
        sims = model.simulate(nsimulations=horizon, repetitions=n_sims, error="add",
                              rng=np.random.RandomState(seed))
    except TypeError:
        sims = model.simulate(nsimulations=horizon, repetitions=n_sims, error="add",
                              random_state=np.random.RandomState(seed))
    return np.asarray(sims).sum(axis=0), float(model.forecast(horizon).sum())


def goal_from_forecast(series, horizon, season_length=7, target_lift=0.05, n_sims=1000, seed=0,
                       method="auto", growth_window=90, n_growth_blocks=6):
    s = series.astype(float)
    if method == "auto":
        need = s.index[-1] - pd.DateOffset(years=1) - pd.Timedelta(days=growth_window)
        method = "yoy" if s.index[0] <= need else "ets"
    if method == "yoy":
        totals, point = _yoy(s, horizon, n_sims, seed, growth_window, n_growth_blocks)
    else:
        totals, point = _ets(s, horizon, season_length, n_sims, seed)
    p10, p50, p90 = np.quantile(totals, [0.1, 0.5, 0.9])
    target = p50 * (1 + target_lift)
    warning = None
    if p10 < 0 <= s.min():
        warning = "the simulated range includes negative totals: this model doesn't fit the series"
        warnings.warn(warning)
    return {"method": method, "baseline_p10": float(p10), "baseline_p50": float(p50), "baseline_p90": float(p90),
            "target": float(target), "prob_baseline_reaches_target": float(np.mean(totals >= target)),
            "point_forecast_total": point, "warning": warning}
```
