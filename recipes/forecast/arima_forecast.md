---
id: arima_forecast
title: SARIMA forecast with prediction intervals
stage: 4
category: forecast
use_when: A single series where you need prediction intervals, or there's autocorrelation smoothing misses. Also takes external drivers (price, promos) through exog.
entry: arima_forecast
inputs:
  - series: pandas Series with a DatetimeIndex at a regular frequency
  - horizon: number of periods to forecast
  - order: (p, d, q)
  - seasonal_order: (P, D, Q, s), or (0, 0, 0, 0) for none
  - alpha: 1 - interval level (0.05 gives 95% intervals)
returns: dict with forecast (mean, lower, upper), adf_p (stationarity test on the raw series), aic, model
prechecks:
  - no missing periods
  - pick d from adf_p (a large p means the raw series isn't stationary, so d=1 is a reasonable start)
requires: [pandas, statsmodels]
source: [general practice]
---
## Read it
The interval is the useful part: plan stock to the upper bound, cash to the lower. Intervals assume the future behaves like the past, so they're too narrow when the business is changing.

ADF p above 0.05 suggests differencing (d=1). Try a few orders and choose by forecast_backtest, using AIC only to break ties.

## Report as
"Expect {mean:,.0f} {units} next period (95% interval {lower:,.0f} to {upper:,.0f})."

## Common mistakes
- Choosing (p, d, q) by AIC on the full series and then reporting in-sample accuracy.

## Code
```python
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller


def arima_forecast(series, horizon, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), alpha=0.05):
    try:  # statsmodels 0.15+ warns unless the return type is chosen explicitly
        adf = adfuller(series.dropna(), result_object=False)
    except TypeError:
        adf = adfuller(series.dropna())
    adf_p = float(adf[1])
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = model.get_forecast(horizon)
    ci = fc.conf_int(alpha=alpha)
    out = pd.DataFrame({"mean": fc.predicted_mean, "lower": ci.iloc[:, 0], "upper": ci.iloc[:, 1]})
    return {"forecast": out, "adf_p": adf_p, "aic": float(model.aic), "model": model}
```
