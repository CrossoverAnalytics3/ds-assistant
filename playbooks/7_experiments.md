# Stage 7: Experiments at scale

Goal: run tests that can detect the effect worth shipping, and read them without fooling ourselves.
Inputs: metric spec (Stage 6), hypothesis, traffic estimates

## Design (before launch)

1. What is the hypothesis, the primary metric and the guardrails?
   Rule: written down before launch; nothing gets added after
   Recipe: none
2. What is the randomization unit?
   Rule: users by default; clusters (cities, friend groups) when users affect each other
   Recipe: none
3. Can the test detect an effect worth shipping?
   Measure: MDE at the planned sample size and duration
   Rule: conversion metrics -> power_sample_size; mean metrics -> power_continuous
   Recipe: power_continuous, power_sample_size
4. Can pre-period data make it cheaper?
   Rule: if last period's value predicts the metric, plan on CUPED and rerun power with its variance reduction
   Recipe: cuped_adjustment
5. Will anyone look before the end?
   Rule: if yes, set sequential boundaries now
   Recipe: sequential_boundaries

## Readout (after the planned duration)

6. Did assignment work?
   Measure: sample ratio mismatch
   Recipe: experiment_scorecard, ab_test_readout
7. What happened to the primary metric and the guardrails?
   Rule: ratio metrics (per session, per order) need the delta method
   Recipe: experiment_scorecard, ratio_metric_delta, cuped_adjustment
8. Was the test randomized by cluster?
   Recipe: cluster_randomized_readout
9. Is the effect wearing off?
   Rule: visible changes need at least two weeks before judging
   Recipe: novelty_check
10. Does the effect differ across pre-defined segments?
    Rule: interaction test first; segments fixed before the test only
    Recipe: heterogeneous_effects, multiple_testing_correction

Output: a one-page scorecard (decision, primary effect with CI, guardrails, caveats)
Gate: the decision follows the scorecard's rule; any override is written down with the reason
