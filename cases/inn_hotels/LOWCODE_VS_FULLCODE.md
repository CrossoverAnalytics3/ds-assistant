# Low-code template vs full-code flow: INN Hotels

I filled every blank in the low-code template with its standard answer and ran it on the same data (`INNHotels_LowCode_Filled.ipynb`). Then I compared it, stage by stage, with the full-code flow (`INNHotels_FullCode_Solution.ipynb`). `lowcode_diagnostics.py` measures the things the template's own steps can't see.

## Running the template as written

The template doesn't run on current libraries. Three one-line fixes, each marked `# COMPAT` in the filled notebook:

- `plot_confusion_matrix` was removed from scikit-learn 1.2, so the import cell fails.
- `%load_ext nb_black` needs a formatter package that isn't installed. It doesn't change results.
- `pd.get_dummies` now returns True/False columns, and statsmodels can't fit on them mixed with numbers. Fixed with `dtype=float`.

Nothing else was changed. The post-pruning step fits all 1,845 candidate trees and took 221 seconds of the 5-minute run.

## Stage by stage

| Stage | Low-code template | Full-code flow | What the difference catches |
|---|---|---|---|
| Overview | `head`, `tail`, `shape`, `info`, `duplicated()` | Same, plus missing values, duplicates with the ID ignored, and 5 sanity rules | `duplicated()` runs with `Booking_ID` still in, so it returns 0. Ignoring the ID shows 10,275 copies (28%). |
| Sanity checks | Zero prices by segment | Zero prices, impossible dates, zero nights, no adults, children over 3 | Both find the 191 zero-priced Online rooms. The template misses the 37 arrivals on 29 Feb 2018, a date that doesn't exist. |
| Price outlier | Values of 500+ replaced by the upper whisker (179.55) | The single 540 value capped at the next highest real price (375.50) | Moving 540 to 179.55 puts that booking below hundreds of real premium-room prices. Tiny effect on scores (1 row), but the wrong order. |
| Children 9 and 10 | Replaced with 3 | Capped at 3 | Same. |
| Univariate | One bar chart per column | Same charts grouped in grids | Same content. |
| Leading questions | Answered through charts, no explicit answers | One section per question, answered in numbers | The template leaves the answers to the presentation. |
| "Family" analysis | `children >= 0 and adults > 1` | Bookings with vs without children | The template's filter keeps every booking with 2+ adults (28,441 rows); only 2,415 actually have a child. It's labeled "families" but measures "2+ adults". |
| "Stayed at least a day" | `week_nights > 0 and weekend_nights > 0` | Total nights, all bookings | The template's filter needs both a weekday and a weekend night, so it drops weekday-only and weekend-only stays: 17,094 of 36,197 bookings with at least one night. |
| Busiest months | Count by month, both years pooled | Count by month and by year | 2017 only covers July to December, so pooling inflates the second half of the year. |
| Year | Not examined; `arrival_year` kept as a feature | Cancellations 14.8% (2017) vs 40.5% (2018) over the same months; year left out of the model | The template's final logistic model keeps `arrival_year` (odds ratio 1.58), a feature with no meaning for 2019 bookings. |
| Group bookings | Not examined | 37% of rows are rooms of groups; 96% of groups share one outcome | Drives the split decision below. |
| Outliers | Boxplots of every numeric column, no decision | IQR table, with a keep or treat decision per column | The template shows outliers but doesn't conclude anything. |
| Split | Random 70/30, `random_state=1`, done twice (once per model) | One stratified 70/30 split that keeps each group on one side | With the template's split, 33.5% of test rows have a room from the same group in train. |
| Logistic fit | Fit with convergence warnings switched off | Same fit, with the non-convergence explained | The template's first model **doesn't converge** (separation on Complementary and Meal Plan 3). The warning filter at the top hides it. |
| Multicollinearity | VIF table | VIF table, with dummy-level VIFs explained | Same check. |
| P-value elimination | Loop, dropping the highest p > 0.05 | Same loop | Same method. It happens to remove the separated features too. |
| Assumptions | VIF only | VIF, sample size, independence, and log-odds linearity plots | The rubric asks to "check assumptions". The template checks one. Price fails linearity (the log-odds rise to about 110 euros, then fall). |
| Threshold | ROC optimum (0.37) and an eyeballed PR crossover (0.42, hard-coded), both on train | ROC optimum and best-F1, computed, on train | Both are on train, which is right. |
| Pre-pruning | Grid with CV on random folds | Wider grid with CV on group folds | Random folds favor trees that memorize groups. |
| Post-pruning | Fits all 1,845 alphas, **picks the alpha with the best test F1** | 40 alphas, picked by group CV on train | Picking on test makes the reported test score a selection score, so it's no longer an honest estimate. |
| Decision rules | `export_text` of the whole tree | Top and bottom leaves as readable rules, with size and cancellation rate | The template prints hundreds of lines; the flow pulls out the rules a manager can act on. |
| Model comparison | Logistic and tree compared separately | One table, plus random vs group split, performance by segment, and revenue captured | The template never puts the two model families side by side, never checks segments, and never puts a number in euros. |
| Recommendations | Empty section | Policies with the numbers behind them | |

## Results side by side

| Model | Template, test F1 (random split) | Full-code, test F1 (group split) |
|---|---|---|
| Logistic regression, tuned threshold | 0.701 (0.37) | 0.702 (0.33) |
| Unpruned tree | 0.803 | 0.728 |
| Pre-pruned tree | 0.754 (50 leaves) | 0.753 (200 leaves) |
| Post-pruned tree | 0.808 (394 leaves) | 0.757 (51 leaves) |

The test sets differ, so compare the patterns, not single numbers. Logistic regression lands at about 0.70 either way. The unpruned and post-pruned trees lose 0.05 to 0.08 once rooms of the same group can't sit on both sides. The pre-pruned tree barely moves, because its limits (depth 6, 50 leaves in the template) stop it from growing deep enough to memorize groups.

## What the template's numbers really measure

Same split and models as the template. The test rows are divided by whether a room from the same group booking was in training:

| Model | Test F1 | Group seen in train | New groups |
|---|---|---|---|
| Logistic regression, 0.37 | 0.701 | 0.765 | 0.653 |
| Tree, unpruned | 0.803 | 0.974 | 0.670 |
| Tree, pre-pruned | 0.754 | 0.836 | 0.690 |
| Tree, post-pruned, alpha picked on test (353 leaves) | 0.808 | 0.924 | 0.721 |
| Tree, post-pruned, alpha picked by CV on train (900 leaves) | 0.802 | 0.936 | 0.703 |

(The diagnostics search 60 alphas instead of 1,845, so the test-picked tree has 353 leaves rather than 394. Its test F1 matches the template's 0.808.)

Read this carefully:

- **Group bookings are easier to predict in general.** Even the logistic regression, which can't memorize, scores 0.11 higher on them.
- **Memorization explains the rest.** The unpruned tree's gap is 0.30, nearly 3 times the logistic regression's. Its 0.803 headline mostly reflects groups it has already seen; on new groups it scores 0.670.
- **Picking the alpha on the test set only added 0.006 here** (0.808 vs 0.802). The cost is small on this data, but after that step the test score is no longer an honest estimate, and on smaller data the gap can be bigger.
- **Random CV folds don't fix it.** Choosing the alpha with plain 5-fold CV on train picks a 900-leaf tree, because random folds also reward memorized groups. Group-aware folds picked 51 leaves in the full-code flow.

## What each flow verifies

| Check | Template | Full-code |
|---|---|---|
| Missing values | via `info()` | yes |
| Duplicate rows | yes, but blind (ID included) | yes, with the ID ignored |
| Impossible values | prices only | prices, dates, guests, nights |
| Target balance | bar chart | bar chart and rate |
| Change over time | no | 2017 vs 2018 |
| Group bookings | no | yes |
| Multicollinearity | yes | yes |
| Logistic convergence | hidden by a warning filter | reported and fixed |
| Log-odds linearity | no | yes |
| Overfitting (train vs test gap) | yes, by eye | yes, in the comparison table |
| Threshold chosen without test data | yes | yes |
| Pruning chosen without test data | **no** | yes |
| Leakage from group bookings | no | yes |
| Performance by segment | no | yes (Corporate recall 17%) |
| Money impact | no | share of canceled revenue flagged |

## Borrowed from the template (now in the full-code notebook)

- **`tail()` next to `head()`.** A cheap check that the whole file loaded.
- **Count tables behind the rate charts** (canceled, not canceled, total and rate per level, with an `All` row) for segment, special requests, repeat guests and month.
- **Price by number of special requests.** Guests who ask for more also pay more (median 95 to 114 euros), so price and requests pull the cancellation odds in opposite directions.
- **Tree size and depth against alpha.** It shows the pruning take the tree from 3,162 leaves (depth 38) to the chosen 51 (depth 10).
- **Threshold results side by side,** one column per threshold, for train and test.

## Bottom line

The template teaches the right sequence: explore, encode, split, fit, prune, tune the threshold, compare. Three steps make its numbers look better than they are: the duplicate check that can't fire, the random split across group bookings, and choosing the pruning on the test set. It also hides the logistic model's convergence failure and keeps `arrival_year`.

The full-code flow keeps the same sequence and adds the checks that catch those, at the cost of more code. On the measure that matters for a new booking, the full-code post-pruned tree is also far simpler (51 leaves against 394).
