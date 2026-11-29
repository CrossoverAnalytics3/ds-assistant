---
id: multiple_testing_correction
title: We ran many tests. Which survive?
stage: 3
category: tests
use_when: More than one hypothesis tested on the same data (several metrics, segments or variants).
entry: multiple_testing_correction
inputs:
  - pvalues: "dict of hypothesis name -> p-value"
  - alpha: family-wide significance level
  - method: holm (controls any false positive) or fdr_bh (controls the share of false positives)
returns: DataFrame with p_value, p_adjusted, reject per hypothesis
prechecks:
  - include every test you ran, not only the interesting ones
requires: [pandas, statsmodels]
source: [general practice]
---
## Read it
With 20 tests at 0.05, you expect about 1 false positive by chance. Holm is strict and right when one false claim is costly. Benjamini-Hochberg (fdr_bh) suits screening many segments where a few false leads are acceptable.

## Report as
"Of {n} hypotheses, {n_reject} hold after {method} correction: {names}."

## Common mistakes
- Correcting only the tests you plan to report.

## Code
```python
import pandas as pd
from statsmodels.stats.multitest import multipletests


def multiple_testing_correction(pvalues, alpha=0.05, method="holm"):
    names = list(pvalues)
    reject, p_adj, _, _ = multipletests([pvalues[n] for n in names], alpha=alpha, method=method)
    return pd.DataFrame({"p_value": [pvalues[n] for n in names], "p_adjusted": p_adj,
                         "reject": reject}, index=names).sort_values("p_value")
```
