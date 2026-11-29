---
id: one_way_anova
title: Do three or more groups differ in their average?
stage: 3
category: tests
use_when: Numeric metric across 3+ independent groups (time on page by language, spend by region).
entry: one_way_anova
inputs:
  - df: the table
  - value_col: numeric metric column
  - group_col: group column
  - alpha: significance level
returns: dict with F, p_value, eta_squared, levene_p, kruskal_p, tukey (DataFrame of pairwise comparisons), reject
prechecks:
  - run assumption_checks; if variances differ (levene_p small) or groups are small and skewed, read kruskal_p instead
requires: [pandas, scipy, statsmodels]
source: [E-news]
---
## Read it
ANOVA says "at least one group differs". Tukey says which pairs, already corrected for testing many pairs. Eta squared is the share of variance the groups explain.

## Report as
"Average time differs by language (F={F:.1f}, p={p_value:.3f}); the gap is between {pair} ({meandiff:.2f} min, Tukey adjusted p={p_adj:.3f})."

## Common mistakes
- Running pairwise t-tests instead of Tukey (inflates false positives).
- Using ANOVA with very unequal variances and group sizes. Use the Kruskal-Wallis result or Welch's ANOVA.

## Code
```python
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def one_way_anova(df, value_col, group_col, alpha=0.05):
    d = df[[value_col, group_col]].dropna()
    groups = [g[value_col].to_numpy() for _, g in d.groupby(group_col)]
    F, p = stats.f_oneway(*groups)
    grand = d[value_col].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((d[value_col] - grand) ** 2).sum()
    tk = pairwise_tukeyhsd(d[value_col], d[group_col], alpha=alpha)
    tukey = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
    return {
        "F": float(F), "p_value": float(p),
        "eta_squared": float(ss_between / ss_total) if ss_total > 0 else float("nan"),
        "levene_p": float(stats.levene(*groups).pvalue),
        "kruskal_p": float(stats.kruskal(*groups).pvalue),
        "tukey": tukey, "reject": bool(p < alpha),
    }
```
