---
id: welch_t_test
title: Do two groups differ in their average?
stage: 3
category: tests
use_when: Numeric metric, two independent groups (A/B page time, treated vs control spend). Welch is the default because it doesn't assume equal variances.
entry: welch_t_test
inputs:
  - a: values for group A (control)
  - b: values for group B (treatment)
  - alpha: significance level
  - alternative: two-sided, less (b < a) or greater (b > a)
returns: dict with mean_a, mean_b, diff (b - a), ci_low, ci_high, t, df, p_value, cohens_d, reject
prechecks:
  - groups are independent (different users, not the same users twice; use paired_t_test for that)
  - each group has roughly 30+ values, or check normality with assumption_checks
requires: [numpy, scipy]
source: [E-news]
---
## Read it
`reject` True means the gap is unlikely if the true means were equal. The CI says how big the gap plausibly is, and that's the number the business cares about. Cohen's d around 0.2 is small, 0.5 medium, 0.8 large (rough conventions).

The CI is always two-sided at 1 - alpha, even for a one-sided test.

## Report as
"Group B averages {mean_b:.2f} vs {mean_a:.2f} for A, a gap of {diff:.2f} (95% CI {ci_low:.2f} to {ci_high:.2f}, p={p_value:.3f})."

## Common mistakes
- Choosing the one-sided direction after seeing the data.
- Running the test on 20 metrics and reporting the one that passed (see multiple_testing_correction).
- Saying "no effect" when p is above alpha. It means "not shown", and a wide CI says the test was too small.

## Code
```python
import numpy as np
from scipy import stats


def welch_t_test(a, b, alpha=0.05, alternative="two-sided"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    res = stats.ttest_ind(b, a, equal_var=False, alternative=alternative)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = b.mean() - a.mean()
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                        / (len(a) + len(b) - 2))
    return {
        "n_a": len(a), "n_b": len(b), "mean_a": a.mean(), "mean_b": b.mean(),
        "diff": diff, "ci_low": diff - tcrit * se, "ci_high": diff + tcrit * se,
        "t": float(res.statistic), "df": float(df), "p_value": float(res.pvalue),
        "cohens_d": diff / pooled_sd if pooled_sd > 0 else float("nan"),
        "reject": bool(res.pvalue < alpha),
    }
```
