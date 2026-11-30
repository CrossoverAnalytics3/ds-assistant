# Stage 10: Audit a claim

Goal: decide whether to accept, question or set aside a number someone else produced: a dashboard, a vendor deck, a teammate's readout, or your own draft before it ships.
Inputs: the claim, its source, whatever data sits behind it

Three layers, in order. A claim that fails an early layer doesn't need the later ones.

Layer 1, the data:

1. What exactly is claimed?
   Measure: the claim restated with every term defined: metric, population, period, comparison
   Rule: a term nobody can finish as "by this I mean specifically ..." -> ask before going further
   Recipe: none
2. How were the rows collected?
   Measure: who is in the sample, who is missing, randomized or self-selected
   Rule: an experiment -> check the split before the result
   Recipe: time_coverage, ab_test_readout
3. Is the comparison like for like?
   Measure: same population, same period length, same definition on both sides
   Rule: a comparison across both category and place (one job in one country against another job in another) -> ask for the matched pairs
   Recipe: calendar_adjusted_change, new_vs_returning
4. Is money in the same prices?
   Recipe: nominal_to_real
5. Could the difference be noise?
   Recipe: bootstrap_ci, two_proportion_z_test
6. Does the average hide opposite trends in the segments?
   Recipe: mix_rate_decomposition, segment_performance

Layer 2, the model:

6b. Is the ratio moving because its base moved?
   Measure: the ratio with and without the numerator items that don't depend on the denominator; the change in the denominator
   Rule: base moved more than 20%, or part of the numerator has no unit underneath -> report the tied rate as the KPI
   Recipe: untied_numerator_check
7. What turns the data into the claim?
   Measure: the formula, model or metric definition, and the assumptions it needs
   Rule: a second reasonable model gives a different answer -> report both
   Recipe: baseline_comparison
8. Is the headline metric a stand-in for something nobody can measure directly?
   Recipe: proxy_metric_validation
9. Were probabilities multiplied, or counts added, as if the units were independent?
   Recipe: duplicate_groups, clumped_outcome_simulation
10. Is an average across many being applied to one path through time?
   Recipe: ensemble_vs_time_average

Layer 3, the motive:

11. Who produced this, and what do they gain if it's believed?
   Recipe: none
12. What was left out?
   Measure: the periods, segments, metrics and guardrails that aren't shown
   Recipe: none
13. Does the conclusion survive a neutral label?
   Measure: reread the claim with the metric renamed "factor X"
   Recipe: none
14. What result would have changed the conclusion?
   Rule: no possible result would -> it's a position; treat it as one
   Recipe: none

Output: accept, ask for specific evidence, or set aside, with the step that decided it
Gate: your own work goes through this before it goes to anyone else
