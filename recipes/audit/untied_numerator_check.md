---
id: untied_numerator_check
title: Is the ratio rising because the denominator fell?
stage: 10
category: audit
use_when: A ratio KPI (attach rate, conversion, revenue per user) moved, and part of its numerator isn't tied to the units in its denominator (a subscription sold without a device, a bulk order, a recurring line), or the denominator itself moved a lot.
entry: untied_numerator_check
inputs:
  - df: one row per period with the numerator parts and the denominator
  - period_col: column that orders the periods
  - tied_cols: numerator columns that come with denominator units (add-ons sold with a device)
  - untied_cols: numerator columns that don't depend on the denominator, or an empty list
  - denominator_col: the denominator (devices, sessions, users)
  - split_period: first period of the "after" window, or None to compare the first and second halves
returns: dict with denominator_change (after vs before, per period), ratio_before, ratio_after, ratio_change, tied_ratio_before, tied_ratio_after, tied_ratio_change, share_of_change_from_untied, untied_denominator_corr, by_period (the ratio with and without the untied parts) and verdict
prechecks:
  - the periods are complete; a partial last period moves the denominator by itself
requires: [pandas, numpy]
source: [general practice]
---
## Read it
A ratio is only a rate when every unit on top could have come from a unit underneath. When part of the numerator moves on its own (a recurring subscription, a card-on-file renewal, a bulk deal), a falling denominator pushes the ratio up with no change in behavior.

The card splits the ratio into the part tied to the denominator and the rest. Read `tied_ratio_change` as the behavior change, and `share_of_change_from_untied` as how much of the headline move is arithmetic. `untied_denominator_corr` near zero, or negative, confirms the untied part doesn't follow the denominator.

Report the tied ratio as the KPI, and the untied line beside it in its own units.

## Report as
"The headline rate went from {ratio_before:.1%} to {ratio_after:.1%} while the base moved {denominator_change:+.0%}. The part tied to the base went from {tied_ratio_before:.1%} to {tied_ratio_after:.1%}; {share_of_change_from_untied:.0%} of the headline move comes from items that don't depend on the base."

## Common mistakes
- Setting a goal on a ratio whose numerator includes items with no unit underneath.
- Celebrating a rising rate in a quarter when volume fell.
- Dropping the untied line entirely. It's real revenue; it needs its own metric.

## Code
```python
import numpy as np
import pandas as pd


def untied_numerator_check(df, period_col, tied_cols, untied_cols, denominator_col, split_period=None):
    d = df.sort_values(period_col).reset_index(drop=True)
    tied = d[list(tied_cols)].sum(axis=1)
    untied = d[list(untied_cols)].sum(axis=1) if untied_cols else pd.Series(0.0, index=d.index)
    den = d[denominator_col].astype(float)
    if split_period is None:
        after = d.index >= len(d) // 2
    else:
        after = (d[period_col] >= split_period).to_numpy()
    if after.all() or not after.any():
        raise ValueError("both windows need at least one period")
    before = ~after

    def ratio(num, mask):
        return float(num[mask].sum() / den[mask].sum())

    r0, r1 = ratio(tied + untied, before), ratio(tied + untied, after)
    t0, t1 = ratio(tied, before), ratio(tied, after)
    total_change, tied_change = r1 - r0, t1 - t0
    share = (total_change - tied_change) / total_change if abs(total_change) > 1e-12 else float("nan")
    den_change = den[after].mean() / den[before].mean() - 1
    corr = float(np.corrcoef(untied, den)[0, 1]) if untied.std() > 0 and den.std() > 0 else float("nan")
    by_period = pd.DataFrame({period_col: d[period_col], "denominator": den,
                              "ratio": (tied + untied) / den, "tied_ratio": tied / den})
    if abs(total_change) < 1e-12:
        verdict = "the headline rate didn't move"
    elif np.isfinite(share) and share > 0.5:
        verdict = "most of the move is arithmetic: untied items held up while the base changed"
    elif np.sign(tied_change) != np.sign(total_change) and abs(tied_change) > 1e-12:
        verdict = "the headline and the tied rate moved in opposite directions"
    else:
        verdict = "most of the move is in the tied rate, so behavior changed"
    return {"denominator_change": float(den_change), "ratio_before": r0, "ratio_after": r1, "ratio_change": total_change,
            "tied_ratio_before": t0, "tied_ratio_after": t1, "tied_ratio_change": tied_change,
            "share_of_change_from_untied": float(share), "untied_denominator_corr": corr,
            "by_period": by_period, "verdict": verdict}
```
