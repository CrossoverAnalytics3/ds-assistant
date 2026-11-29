# Stage 5: Validate and translate

Goal: prove the model is worth using, then say what it means in the business's own numbers.
Inputs: candidate models, validation data, decision contract

1. Does it beat a simple rule?
   Rule: no clear lift over the best baseline -> stop and report that
   Recipe: baseline_comparison
2. Is it memorizing?
   Measure: train minus validation score
   Rule: gap over 0.05 -> prune or regularize, back to Stage 4
   Recipe: overfit_gap
3. Is the score stable?
   Measure: CV mean and std
   Recipe: cross_validation_stability
4. How good is it, in the right metric?
   - classification -> Recipe: classification_metrics
   - regression -> Recipe: regression_error_business
   - forecast -> Recipe: forecast_backtest
   - clusters -> Recipe: cluster_stability
   - LLM output -> Recipe: llm_eval_harness
5. Where should the cutoff be?
   Measure: total cost at each threshold, on validation
   Rule: never pick it on test
   Rule: no agreed costs yet -> threshold_from_curves, then ask for costs
   Recipe: threshold_from_cost, threshold_from_curves
6. Can we trust the probabilities? (when the probability itself is used)
   Recipe: calibration_check
7. How well does it rank? (when only the top N get action)
   Recipe: lift_gains
8. What does it rely on?
   Rule: top driver known only after the outcome -> leakage, back to Stage 2
   Recipe: feature_importance
9. Does it work for every segment?
   Rule: flagged segments get a decision, written down
   Recipe: segment_performance
10. Final score, once.
    Rule: model, features and threshold are frozen before this runs
    Recipe: holdout_final_eval
11. What is it worth?
    Measure: net value vs "act on nobody" and "act on everyone"
    Rule: no agreed costs but rows carry money (revenue, order value) -> value_capture
    Recipe: business_impact, value_capture
11b. Is expected value a safe guide for this decision?
    Measure: how often the decision repeats, its size against the budget that absorbs a loss, whether it can be undone, whether errors arrive together
    Rule: one-off, large or hard to undo -> ensemble_vs_time_average before quoting an expected value
    Rule: the plan depends on a count and units share a cause (group bookings, one employer, one production line) -> clumped_outcome_simulation
    Recipe: ensemble_vs_time_average, clumped_outcome_simulation
12. How will we know when it breaks?
    Measure: PSI per feature on each new batch
    Rule: PSI over 0.25 on a top feature -> recheck performance before trusting scores
    Recipe: drift_psi

Output: a one-page readout (decision, value, limits, monitoring plan)
Gate: every number in the readout has a run ID
