# Stage 6: Product metrics

Goal: agree on what success means for the product, measure it the same way every time, and set a goal against a real baseline.
Inputs: decision contract (Stage 1), event log

1. What is the one number that says the product is working (the north star)?
   Measure: a metric that rises only when users get value (e.g. weekly active buyers, messages sent between friends)
   Rule: it must move within weeks and be hard to game; revenue alone is usually an outcome, not a north star
   Recipe: none
2. What are its inputs?
   Measure: a metric tree (north star = users x frequency x value per use)
   Rule: every node has an owner and moves independently
   Recipe: metric_tree_decomposition
2b. Does the metric measure what its name claims?
   Measure: the link between the quick metric and the slow outcome it stands for, overall and within segments; past experiments where both were measured
   Rule: no link, or a link in only some segments -> it's a label; pick another metric or measure the outcome directly
   Recipe: proxy_metric_validation
3. What could get worse while the north star improves (guardrails)?
   Measure: latency, crash rate, unsubscribes, complaints, revenue per user
   Recipe: none (they become guardrails in experiment_scorecard)
4. How many people use the product, and how often?
   Measure: DAU, WAU, MAU on 28-day windows, stickiness
   Recipe: engagement_metrics
4b. What flows are behind the active count?
   Measure: new, retained, resurrected and churned per period; quick ratio
   Rule: explain a change in the count with the flows, never with the count alone
   Recipe: growth_accounting
5. Where do users drop out of the main flow?
   Measure: step-to-step conversion in order, within a stated window
   Recipe: funnel_conversion
5b. How many customers are really new?
   Measure: new vs returning with one fixed lookback for every period compared
   Rule: never compare "first ever seen" counts across periods with different history
   Recipe: new_vs_returning
5c. Are the rates by group real, or small-sample noise?
   Measure: each group's rate pooled toward the overall rate, with an interval
   Rule: rank, benchmark and set group targets on pooled rates; groups under the minimum sample get no target of their own
   Recipe: pooled_group_rates
6. Do new users come back?
   Measure: classic day 1, 7, 30 retention; monthly cohorts for the long view
   Recipe: retention_curve, cohort_retention
7. What should the goal be?
   Measure: baseline forecast range for the goal period; chance the baseline alone reaches the target
   Rule: a goal the baseline reaches in more than half of simulated futures isn't a goal
   Recipe: goal_from_forecast
8. Is the metric behaving normally day to day?
   Recipe: metric_anomaly_flag

Output: a metric spec (definition, owner, guardrails, goal, SQL), a baseline dashboard
Gate: every metric has a written definition and a SQL version before anyone sets a goal on it
