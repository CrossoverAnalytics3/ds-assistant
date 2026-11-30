# Stage 8: Causal inference without an experiment

Goal: estimate the effect of a change that wasn't randomized, and say how much to trust it.
Inputs: what changed, where, when; panel or user-level data

1. Can we still run an experiment (holdout, staged rollout)?
   Rule: yes -> Stage 7; the methods below are the fallback
   Recipe: none
1b. Is the only evidence a before-and-after on one series?
   Measure: the change at the event against the same change at every other split date
   Rule: a third or more of ordinary splits move as much -> no evidence of an effect; find a control group
   Recipe: before_after_placebo
2. Did a group of units get the change at a known time?
   Measure: difference-in-differences with a pre-trend check
   Recipe: diff_in_diff
3. Did one unit (a country, a city) get the change?
   Measure: synthetic twin from untreated units, with placebo tests
   Recipe: synthetic_control
4. Did users choose the treatment themselves?
   Measure: matched comparison on pre-choice covariates, with a balance check
   Rule: balance (all standardized differences under 0.1) before reading the effect
   Recipe: propensity_matching
5. What could still explain the result?
   Measure: list of things that changed at the same time, unmeasured drivers of choice
   Recipe: none

Output: effect estimate with CI, the assumption it rests on, and the evidence for that assumption
Gate: every causal claim names its assumption (parallel trends, a good pre-period fit, no unmeasured confounders)
