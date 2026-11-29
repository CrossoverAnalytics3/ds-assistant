# Stage 4: Route and build

Goal: the simplest model that answers the decision, built without leaking.
Inputs: decision contract, Stage 2 and 3 findings

## A. Route by problem type

| The decision needs | Route to |
|---|---|
| yes/no prediction (cancel, fail, churn) | B, then C-classification |
| a number (price, spend) | B, then C-regression |
| a count per unit (claims, tickets) | B, then poisson_regression |
| time until an event, with active units | survival_curves, cox_ph |
| a future value of a series (demand) | D |
| groups with no label (segments) | E |
| rare oddities with few labels (fraud) | anomaly_detection |
| products bought together | market_basket_pairs |
| text into categories or fields | F |

## B. Split and prep (supervised routes)

1. Split first.
   Rule: time-ordered or predicting the future -> time split; otherwise stratified
   Rule: duplicate_groups said split_by_group -> stratified_split with group_col
   Recipe: stratified_split, time_based_split
2. Fix impossible values found by domain_rules.
   Recipe: fix_impossible_values
3. Fill gaps, with statistics from train only.
   Recipe: group_median_impute
4. Transform skewed features (linear models only).
   Recipe: log_transform, outlier_capping
5. Dates and high-cardinality categories.
   Recipe: date_features, target_encode
6. Encode and scale inside the pipeline.
   Recipe: build_preprocessor
7. Linear model? Remove redundant features.
   Recipe: vif_loop
8. Imbalanced target? Resample inside the pipeline, or use class weights.
   Recipe: resample_in_pipeline

## C. Model sequence (classification and regression)

Always in this order, each one judged on validation:

1. An explainable model first.
   - classification -> Recipe: logit_pvalue_elimination, logistic_regression_odds, decision_tree_pruned
   - check each continuous feature's shape before reading its coefficient -> Recipe: logit_linearity_check
   - regression -> Recipe: linear_regression_ols, regularized_regression
2. Ensembles, compared on equal footing.
   Measure: train vs val score and the gap
   Recipe: tree_ensembles_compare
3. Tune the top 2 or 3.
   Rule: if the top combos sit within one CV std, pick the simplest
   Rule: grouped split -> pass groups so folds keep groups together
   Recipe: hyperparameter_search
4. Stack only if tuned models are close and differ in their mistakes.
   Recipe: stacking_ensemble

## D. Forecasting

1. Baseline first.
   Recipe: seasonal_naive_forecast
2. Smoothing, then SARIMA if intervals or drivers are needed.
   Recipe: exponential_smoothing_forecast, arima_forecast
3. Choose by forecast_backtest in Stage 5, never by in-sample fit.

## E. Segmentation

1. Scale features, optionally compress.
   Recipe: pca_reduce
2. Cluster and choose k.
   Recipe: kmeans_clustering, hierarchical_clustering
3. Name each segment in business words.
   Recipe: cluster_profiles

## F. Text

1. Keyword baseline first.
   Recipe: text_classification_baseline
2. LLM extraction with schema checks.
   Recipe: llm_json_extraction
3. Questions over documents or databases.
   Recipe: rag_qa, text_to_sql

## G. Special routes

1. Counts per unit, with exposure.
   Rule: dispersion over 1.5 -> negative binomial
   Recipe: poisson_regression
2. Time to an event, with units still active.
   Rule: keep censored units; check proportional hazards before quoting ratios
   Recipe: survival_curves, cox_ph
3. Rare oddities with few labels.
   Rule: route flags to human review and record verdicts as future labels
   Recipe: anomaly_detection
4. Products bought together.
   Rule: rank by lift with a support floor, not by confidence
   Recipe: market_basket_pairs

Output: candidate models with validation scores (run IDs)
Gate: test set untouched; every fitted step learned from train only
