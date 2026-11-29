---
id: business_impact
title: What is the model worth in money?
stage: 5
category: validate
use_when: Final translation of any yes/no model for the decision-maker.
entry: business_impact
inputs:
  - tp: true positives at the chosen threshold
  - fp: false positives
  - fn: false negatives
  - tn: true negatives
  - value_tp: money gained per caught positive (saved repair, retained revenue)
  - cost_fp: money lost per false alarm (inspection, discount given away)
  - cost_fn: money lost per missed positive
  - scale_to: number of cases per period to scale results to (e.g. bookings per month), or None
returns: dict with net value of the model and of two baseline policies (act on nobody, act on everyone), gain over the best baseline, and scaled versions
prechecks:
  - counts come from the test set via holdout_final_eval, or are clearly labeled as validation
  - money values come from the case file, agreed with the business
  - the decision is small and repeated many times; for a one-off or irreversible decision run ensemble_vs_time_average, and when errors arrive together run clumped_outcome_simulation
requires: [none]
source: [ReneWind, INN Hotels]
---
## Read it
Always compare against the policies the business could follow without a model. If "inspect everything" beats the model, the model isn't needed. If "do nothing" is close, the problem may not be worth solving.

## Report as
"Per {scale_to:,} cases, the model is worth {model_scaled:,.0f}, which is {gain_scaled:,.0f} more than {best_baseline}."

## Common mistakes
- Reporting gross savings without subtracting the cost of false alarms.
- Comparing to "do nothing" only, when "act on everyone" is cheaper than it sounds.
- Reading the total as a promise. It's an average over many cases; one large or clumped loss can sit far from it.

## Code
```python
def business_impact(tp, fp, fn, tn, value_tp, cost_fp, cost_fn, scale_to=None):
    n, pos, neg = tp + fp + fn + tn, tp + fn, fp + tn
    policies = {
        "model": tp * value_tp - fp * cost_fp - fn * cost_fn,
        "act_on_nobody": -pos * cost_fn,
        "act_on_everyone": pos * value_tp - neg * cost_fp,
    }
    best_baseline = max(("act_on_nobody", "act_on_everyone"), key=lambda k: policies[k])
    out = {"n": n, "policies": policies, "best_baseline": best_baseline,
           "gain_over_best_baseline": policies["model"] - policies[best_baseline]}
    if scale_to:
        f = scale_to / n
        out["scaled"] = {k: v * f for k, v in policies.items()}
        out["gain_scaled"] = out["gain_over_best_baseline"] * f
    return out
```
