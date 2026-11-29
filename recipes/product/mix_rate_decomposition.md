---
id: mix_rate_decomposition
title: Did the rate change, or did the mix of users change?
stage: 9
category: product
use_when: A rate metric (conversion, retention, average order value) moved and the segment mix may have shifted (more mobile traffic, more new users).
entry: mix_rate_decomposition
inputs:
  - df: rows with a period label, a segment, and the rate's numerator and denominator
  - period_col: period column
  - base: earlier period label
  - current: later period label
  - segment_col: segment column
  - numerator_col: numerator column (conversions, revenue)
  - denominator_col: denominator column (visits, orders)
returns: dict with rate_base, rate_current, total_change, mix_effect, rate_effect, interaction, by_segment table, simpsons (True if every segment moved opposite to the total)
prechecks:
  - segments are the same in both periods
requires: [numpy, pandas]
source: [general practice]
---
## Read it
The overall rate is a weighted average of segment rates. Its change splits exactly into:
- **mix effect:** traffic moved toward segments with lower (or higher) rates;
- **rate effect:** rates changed within segments;
- **interaction:** both at once (usually small).

If the mix effect dominates, nothing broke: the audience changed. If `simpsons` is True, every segment improved while the total fell (or the reverse), the classic sign that the headline number misleads.

## Report as
"Conversion fell {total:+.2%} points; {mix_share:.0%} of that is mix (more {segment} traffic, which converts lower), and rates within segments barely moved."

## Common mistakes
- Raising an alarm on a falling rate caused entirely by a mix shift.
- Using segments too coarse to capture the shift.

## Code
```python
import numpy as np
import pandas as pd


def mix_rate_decomposition(df, period_col, base, current, segment_col, numerator_col, denominator_col):
    g = df[df[period_col].isin([base, current])].groupby([period_col, segment_col])[[numerator_col, denominator_col]].sum()
    b, c = g.loc[base], g.loc[current]
    segs = b.index.union(c.index)
    b, c = b.reindex(segs, fill_value=0), c.reindex(segs, fill_value=0)
    w0, w1 = b[denominator_col] / b[denominator_col].sum(), c[denominator_col] / c[denominator_col].sum()
    r0 = (b[numerator_col] / b[denominator_col]).fillna(0)
    r1 = (c[numerator_col] / c[denominator_col]).fillna(0)
    mix, rate, inter = ((w1 - w0) * r0), (w0 * (r1 - r0)), ((w1 - w0) * (r1 - r0))
    R0, R1 = b[numerator_col].sum() / b[denominator_col].sum(), c[numerator_col].sum() / c[denominator_col].sum()
    seg_moves = np.sign((r1 - r0)[(w0 > 0) & (w1 > 0)])
    simpsons = bool(len(seg_moves) > 1 and (seg_moves == -np.sign(R1 - R0)).all() and R1 != R0)
    table = pd.DataFrame({"weight_base": w0, "weight_current": w1, "rate_base": r0, "rate_current": r1,
                          "mix": mix, "rate": rate, "interaction": inter})
    return {"rate_base": float(R0), "rate_current": float(R1), "total_change": float(R1 - R0),
            "mix_effect": float(mix.sum()), "rate_effect": float(rate.sum()), "interaction": float(inter.sum()),
            "by_segment": table, "simpsons": simpsons}
```
