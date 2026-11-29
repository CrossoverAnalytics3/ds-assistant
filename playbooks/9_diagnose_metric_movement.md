# Stage 9: Diagnose a metric movement

Goal: answer "why did the metric move?" in an order that rules out the boring causes first.
Inputs: the metric, its definition (Stage 6), daily history, dimensions

1. Is the movement real?
   Measure: deviation from the same weekday over recent weeks, in robust z-scores
   Rule: |z| under 2 -> noise, stop here
   Recipe: metric_anomaly_flag
2. Is it a measurement or calendar problem?
   Measure: logging changes, pipeline delays, partial days, a definition change; open days and holidays in each period
   Recipe: calendar_adjusted_change
3. Which input moved?
   Measure: the metric tree, contribution per factor
   Recipe: metric_tree_decomposition
4. Where did it move?
   Measure: share of the change by segment, for each dimension (country, platform, app version, channel)
   Rule: one segment carrying most of the change -> a specific cause; spread evenly -> something global
   Recipe: metric_drop_drilldown
5. For a rate: did the rate change, or the mix?
   Measure: mix effect vs rate effect; Simpson's check
   Recipe: mix_rate_decomposition
6. What changed at the same time?
   Measure: launches, experiments, marketing, pricing, competitor moves, seasonality last year
   Rule: a suspect that acts with a delay (spend, signups, wait times) -> measure the delay before ruling it in or out
   Recipe: response_lag

Output: a short note: what moved, by how much, where, the most likely cause, and what would confirm it
Gate: no cause is reported without the step that rules out measurement problems
