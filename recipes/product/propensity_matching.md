---
id: propensity_matching
title: Compare users who opted in with similar users who didn't
stage: 8
category: product
use_when: Users chose a feature themselves (joined a program, turned on a setting) and you want its effect. Choosers differ from non-choosers, so a raw comparison is biased.
entry: propensity_matching
inputs:
  - df: one row per user
  - treated_col: 1 if the user opted in
  - outcome_col: outcome measured after opting in
  - covariates: columns measured before the choice that drive both choosing and the outcome
  - caliper: largest allowed match distance, in standard deviations of the logit propensity
returns: dict with att (effect on those who opted in), ci_low, ci_high, naive_diff, matched_share, balance (standardized mean difference per covariate, before and after)
prechecks:
  - covariates are all pre-choice
  - every important driver of the choice is measured (matching can't fix what it can't see)
requires: [numpy, pandas, scikit-learn]
source: [general practice]
---
## Read it
Each opted-in user is paired with the most similar non-user by predicted probability of opting in. Check `balance` first: after matching, every covariate's standardized difference should be under 0.1. Then compare `att` with `naive_diff`; the gap is the selection bias the raw comparison carried.

Matching only corrects for what's in `covariates`. If motivated users both opt in and spend more for reasons you didn't measure, the estimate still includes that. Treat the result as evidence to test, not a final answer. The interval here ignores uncertainty from estimating the propensity, so it's a little too narrow.

## Report as
"Users who turned on {feature} spend {naive:+.1f} more, but compared with similar users who didn't, the difference is {att:+.1f} (95% CI {lo:+.1f} to {hi:+.1f}). Most of the raw gap is who opts in, not what the feature does."

## Common mistakes
- Matching on behavior measured after the choice.
- Skipping the balance check.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def propensity_matching(df, treated_col, outcome_col, covariates, caliper=0.2):
    X = StandardScaler().fit_transform(df[covariates].astype(float))
    t = df[treated_col].to_numpy().astype(int)
    y = df[outcome_col].to_numpy(float)
    p = LogisticRegression(C=1e6, max_iter=2000).fit(X, t).predict_proba(X)[:, 1].clip(1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    ti, ci = np.where(t == 1)[0], np.where(t == 0)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(logit[ci].reshape(-1, 1))
    dist, idx = nn.kneighbors(logit[ti].reshape(-1, 1))
    ok = dist[:, 0] <= caliper * logit.std()
    mt, mc = ti[ok], ci[idx[ok, 0]]
    diffs = y[mt] - y[mc]
    att, se = diffs.mean(), diffs.std(ddof=1) / np.sqrt(len(diffs))

    def smd(a, b):
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return (a.mean() - b.mean()) / sd if sd > 0 else 0.0

    raw = df[covariates].astype(float).to_numpy()
    balance = pd.DataFrame({"smd_before": [smd(raw[ti, j], raw[ci, j]) for j in range(len(covariates))],
                            "smd_after": [smd(raw[mt, j], raw[mc, j]) for j in range(len(covariates))]},
                           index=covariates)
    return {"att": float(att), "ci_low": float(att - 1.96 * se), "ci_high": float(att + 1.96 * se),
            "naive_diff": float(y[ti].mean() - y[ci].mean()), "matched_share": float(ok.mean()),
            "balance": balance}
```
