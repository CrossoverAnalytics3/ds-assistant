---
id: heterogeneous_effects
title: Does the effect differ across segments?
stage: 7
category: product
use_when: After the overall readout, to check whether a segment (country, platform, new vs existing users) gains or loses.
entry: heterogeneous_effects
inputs:
  - df: one row per randomized user
  - group_col: arm column
  - metric_col: metric column
  - segment_col: segment column, fixed before assignment
  - control: control arm label
  - treatment: treatment arm label
  - alpha: family-wide significance level
returns: dict with table (per segment n, diff, CI, p, Holm-adjusted p) and interaction_p (does the effect differ by segment at all)
prechecks:
  - the segment is known before assignment (a segment defined by post-treatment behavior is biased)
requires: [numpy, pandas, scipy, statsmodels]
source: [general practice]
---
## Read it
Start with `interaction_p`: if it's large, the data can't tell the segments apart, and segment-level "wins" are noise. If it's small, read the Holm-adjusted p-values to see which segments differ. With 10 segments, one will look significant by chance about 40% of the time without correction.

Segments must be fixed before the test. Splitting by something the treatment can change (sessions during the test, levels reached) compares different kinds of users, not the same users with and without the change.

## Report as
"The effect differs by {segment} (interaction p={p:.3f}): {seg_a} gains {d_a:+.2f}, while {seg_b} shows {d_b:+.2f}."

## Common mistakes
- Hunting through segments until one is significant.
- Segmenting on a post-treatment variable.

## Code
```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.anova import anova_lm


def heterogeneous_effects(df, group_col, metric_col, segment_col, control, treatment, alpha=0.05):
    d = df[df[group_col].isin([control, treatment])].copy()
    rows = []
    for seg, g in d.groupby(segment_col):
        a, b = g.loc[g[group_col] == control, metric_col], g.loc[g[group_col] == treatment, metric_col]
        res = stats.ttest_ind(b, a, equal_var=False)
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        diff = b.mean() - a.mean()
        rows.append({"segment": seg, "n": len(g), "control_mean": a.mean(), "diff": diff,
                     "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se, "p_value": res.pvalue})
    table = pd.DataFrame(rows).set_index("segment")
    table["p_holm"] = multipletests(table["p_value"], alpha=alpha, method="holm")[1]
    d = d.rename(columns={group_col: "_g", metric_col: "_y", segment_col: "_s"})
    full = smf.ols("_y ~ C(_g) * C(_s)", data=d).fit()
    reduced = smf.ols("_y ~ C(_g) + C(_s)", data=d).fit()
    interaction_p = float(anova_lm(reduced, full)["Pr(>F)"].iloc[1])
    return {"table": table, "interaction_p": interaction_p}
```
