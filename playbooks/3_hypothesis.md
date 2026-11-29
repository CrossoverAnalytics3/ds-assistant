# Stage 3: Hypothesis tests

Goal: turn Stage 2 patterns into claims with a p-value, an effect size and an interval.
Inputs: Stage 2 findings, decision contract

Before any test: write the hypothesis, the direction and alpha in the run log. Never choose them after seeing the result.

1. Is this an A/B test readout?
   Measure: sample ratio mismatch first, then the lift with a CI
   Rule: SRM p under 0.001 -> stop, the split is broken
   Recipe: ab_test_readout
2. Did the test have enough users?
   Measure: required n for the minimum effect worth detecting
   Rule: actual n far below required -> report "inconclusive", not "no effect"
   Recipe: power_sample_size
3. Which test fits? Route by metric type and design:
   - numeric metric, 2 independent groups -> Recipe: welch_t_test
   - numeric metric, same units before/after -> Recipe: paired_t_test
   - numeric metric, 3+ groups -> Recipe: one_way_anova
   - yes/no metric, 2 groups -> Recipe: two_proportion_z_test
   - two categorical variables -> Recipe: chi_square_independence
   - small, skewed or ordinal groups -> Recipe: mann_whitney
   - a statistic with no formula (median, ratio, revenue per user) -> Recipe: bootstrap_ci
4. Are the assumptions safe?
   Measure: Shapiro per group, Levene across groups
   Rule: small and non-normal -> use the rank-based recommendation
   Recipe: assumption_checks
5. How big is the effect?
   Measure: difference with 95% CI, plus Cohen's d, Cramér's V or eta squared
   Rule: significant but tiny -> say so; the business decides if it's worth acting on
   Recipe: welch_t_test, bootstrap_ci
6. Did we run more than one test?
   Measure: adjusted p-values across every test run on this data
   Rule: report only hypotheses that survive correction
   Recipe: multiple_testing_correction

Output: one line per hypothesis (claim, effect, CI, adjusted p, run ID)
Gate: each claim states its effect size, not only its p-value
