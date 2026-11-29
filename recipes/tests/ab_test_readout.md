---
id: ab_test_readout
title: Read out an A/B test, safely
stage: 3
category: tests
use_when: A finished randomized test with a conversion-style metric.
entry: ab_test_readout
inputs:
  - conv_a: conversions in A (control)
  - n_a: users in A
  - conv_b: conversions in B
  - n_b: users in B
  - expected_share_a: planned share of traffic in A (0.5 for 50/50)
  - alpha: significance level
  - srm_alpha: p-value below which the traffic split is treated as broken
returns: dict with srm_p, srm_ok, the two_proportion_z_test result, decision text
prechecks:
  - the test ran its planned duration (no peeking)
  - sample size was planned with power_sample_size
requires: [scipy, statsmodels]
source: [E-news]
---
## Read it
Sample ratio mismatch (SRM) first. If a 50/50 test came back 52/48 on 100,000 users, randomization or logging broke, and the lift can't be trusted no matter how good it looks. Only then read the rate test.

The 0.001 SRM cutoff is a common convention. Pick yours before the test starts.

## Report as
"Traffic split is healthy (SRM p={srm_p:.2f}). B lifts conversion by {diff:+.1%} points (95% CI {ci_low:+.1%} to {ci_high:+.1%}). Decision: {decision}."

## Common mistakes
- Reading the lift before checking SRM.
- Shipping on a "significant" lift whose CI includes effects too small to pay for themselves.

## Code
```python
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest


def ab_test_readout(conv_a, n_a, conv_b, n_b, expected_share_a=0.5, alpha=0.05,
                    srm_alpha=0.001):
    total = n_a + n_b
    srm_p = float(stats.chisquare([n_a, n_b], [total * expected_share_a,
                                               total * (1 - expected_share_a)]).pvalue)
    out = {"srm_p": srm_p, "srm_ok": srm_p >= srm_alpha}
    if not out["srm_ok"]:
        out["decision"] = "stop: traffic split is broken, fix assignment before reading results"
        return out
    z, p = proportions_ztest([conv_b, conv_a], [n_b, n_a])
    lo, hi = confint_proportions_2indep(conv_b, n_b, conv_a, n_a, method="newcomb", alpha=alpha)
    ra, rb = conv_a / n_a, conv_b / n_b
    out.update({"rate_a": ra, "rate_b": rb, "diff": rb - ra, "ci_low": float(lo),
                "ci_high": float(hi), "p_value": float(p)})
    if p < alpha and lo > 0:
        out["decision"] = "B wins: lift is significant and the CI is above zero"
    elif p < alpha and hi < 0:
        out["decision"] = "B loses: keep A"
    else:
        out["decision"] = "inconclusive: the CI includes zero"
    return out
```
