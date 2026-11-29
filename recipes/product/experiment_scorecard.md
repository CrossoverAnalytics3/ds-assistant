---
id: experiment_scorecard
title: One decision table for an experiment
stage: 7
category: product
use_when: The final readout of any A/B test with a primary metric and guardrails. This is the slide the decision gets made from.
entry: experiment_scorecard
inputs:
  - metrics: "dict of name -> {a: values per user (control), b: values per user (treatment), role: primary or guardrail, good: up or down, margin: largest acceptable relative harm for a guardrail, e.g. 0.01}"
  - n_a: users assigned to control
  - n_b: users assigned to treatment
  - expected_share_a: planned share of users in control
  - alpha: significance level
returns: dict with table (per metric means, relative change, CI of the relative change, p, status), srm_p, decision
prechecks:
  - metrics and guardrails chosen before the test started
  - test ran for its planned duration
requires: [numpy, pandas, scipy]
source: [general practice]
---
## Read it
The decision rule, in order:
1. **Sample ratio mismatch** (p below 0.001): stop, the assignment is broken.
2. **Any guardrail breached** (its CI includes harm beyond the margin): don't ship as is.
3. **Primary metric** significantly better: ship. Significantly worse: don't. Otherwise: inconclusive.

Guardrails use a non-inferiority rule. With the change measured so that positive is good: **pass** when the CI's lower end is above minus the margin (harm beyond the margin is ruled out); **breached** when the change is significantly negative and worse than the margin; otherwise **unproven**. "No significant change" on a noisy guardrail isn't a pass.

## Report as
"Primary: {primary} {rel:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}). Guardrails: {guardrail_summary}. Decision: {decision}."

## Common mistakes
- Adding metrics after seeing results.
- Treating a non-significant guardrail as "safe" when its CI still includes serious harm.

## Code
```python
import numpy as np
import pandas as pd
from scipy import stats


def experiment_scorecard(metrics, n_a, n_b, expected_share_a=0.5, alpha=0.05):
    total = n_a + n_b
    srm_p = float(stats.chisquare([n_a, n_b], [total * expected_share_a, total * (1 - expected_share_a)]).pvalue)
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for name, m in metrics.items():
        a, b = np.asarray(m["a"], float), np.asarray(m["b"], float)
        ma, mb = a.mean(), b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        rel, rel_se = (mb - ma) / ma, se / abs(ma)
        lo, hi = rel - z * rel_se, rel + z * rel_se
        p = float(2 * stats.norm.sf(abs((mb - ma) / se)))
        sign = 1 if m.get("good", "up") == "up" else -1
        g, g_lo, g_hi = rel * sign, *(sorted((lo * sign, hi * sign)))  # change measured so that + is good
        if m["role"] == "guardrail":
            margin = m.get("margin", 0.0)
            if g_lo >= -margin:
                status = "pass"            # harm beyond the margin is ruled out
            elif g_hi < 0 and g < -margin:
                status = "breached"        # significantly worse, by more than the margin
            else:
                status = "unproven"        # too noisy to rule out harm beyond the margin
        else:
            status = "better" if p < alpha and g > 0 else "worse" if p < alpha else "no clear change"
        rows.append({"metric": name, "role": m["role"], "control": ma, "treatment": mb, "relative_change": rel,
                     "ci_low": lo, "ci_high": hi, "p_value": p, "status": status})
    table = pd.DataFrame(rows).set_index("metric")
    guards = table[table["role"] == "guardrail"]["status"]
    primary = table[table["role"] == "primary"]["status"]
    if srm_p < 0.001:
        decision = "stop: sample ratio mismatch, fix assignment before reading results"
    elif (guards == "breached").any():
        decision = "don't ship: a guardrail is breached"
    elif (primary == "better").all():
        decision = "ship" if not (guards == "unproven").any() else "ship with caution: a guardrail is unproven"
    elif (primary == "worse").any():
        decision = "don't ship: the primary metric got worse"
    else:
        decision = "inconclusive: no clear change in the primary metric"
    return {"table": table, "srm_p": srm_p, "decision": decision}
```
