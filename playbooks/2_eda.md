# Stage 2: Guided EDA

Goal: know the data well enough to form testable hypotheses.
Inputs: decision contract, dataset

1. What is one row?
   Measure: rows vs unique IDs
   Recipe: data_overview
2. Anything missing or duplicated?
   Measure: null % per column, duplicate rows (with and without the ID column)
   Rule: many duplicates once the ID is ignored -> question 2b
   Recipe: missing_and_duplicates
2b. Are identical rows really one event? (group bookings, multi-item orders)
   Measure: share of rows in groups, outcome agreement within groups
   Rule: split_by_group True -> pass group_id to every split and CV in Stage 4
   Recipe: duplicate_groups
3. How is the target split?
   Measure: class shares
   Rule: minority under 20% -> flag imbalance for Stage 4
   Recipe: target_balance
4. Any values that can't be real?
   Measure: count of impossible values (negative counts, dates out of order, dates that don't exist)
   Recipe: domain_rules
5. What shape is each variable?
   Measure: skew, IQR outliers
   Rule: |skew| over 1 -> suggest log transform in Stage 4
   Recipe: univariate_profile
6. What moves with the target?
   Measure: target rate by category, correlations
   Recipe: bivariate_vs_target
7. Which features repeat each other?
   Measure: correlation pairs above 0.8
   Rule: flagged pairs -> VIF loop in Stage 4 if the model is linear
   Recipe: correlation_matrix
8. Is any feature too good to be true?
   Measure: single-feature AUC
   Rule: AUC 0.95 or more -> confirm it's known at decision time, or drop it
   Recipe: leakage_scan
9. How do segments differ? (when the question is about segments)
   Measure: count, mean, median per group
   Recipe: group_comparison
10. Does the question need a derived business amount? (fees, commissions)
    Measure: the amount per row and in total
    Recipe: tiered_business_metric
11. Does the data cover time evenly? (any date column)
    Measure: missing periods, rows per period
    Rule: gaps -> fill or flag before Stage 4; time order -> time_based_split
    Recipe: time_coverage
12. For customer data: do people come back, and who matters most?
    Measure: cohort retention, RFM scores
    Recipe: cohort_retention, rfm_segments

Output: findings (text, number, run ID)
Gate: no modeling code here
