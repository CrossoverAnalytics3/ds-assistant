# Case: INN Hotels cancellations

Three things live here:

1. **`INNHotels_FullCode_Solution.ipynb` / `.html`**: the full-code solution, written from scratch against the course template and rubric. The `.html` is the submission format.
2. **`library_vs_notebook.py`**: the recipe library run on the same data, before and after the fixes this case exposed.
3. **`LOWCODE_VS_FULLCODE.md`**: the course's low-code template, filled in and run (`INNHotels_LowCode_Filled.ipynb`), compared stage by stage with the full-code flow. `lowcode_diagnostics.py` measures what the template's steps can't see.

`INNHotelsGroup.csv` is git-ignored. Put it in this folder to rerun either one.

## Decision contract

- **Decision:** which bookings get a deposit request, a reminder, or count toward overbooking.
- **Unit:** one booking (one room).
- **Target:** `booking_status` = Canceled, known at or after arrival.
- **Banned fields:** none recorded after booking. `arrival_year` is held out because future bookings carry unseen years.
- **Costs:** not given in the brief. Thresholds come from `threshold_from_curves` and money from `value_capture` until the hotel prices a miss and a false alarm.

## What the notebook found

- **Group bookings:** 37.4% of rows share every detail with another booking, and 95.8% of those groups share one outcome. A random split inflates the trees: the unpruned tree scores 0.97 F1 on rooms whose group it saw and 0.64 on new groups. Part of that gap is that group bookings are easier to predict (logistic regression, which can't memorize, also scores 0.74 against 0.65), but the tree's gap is 3 times larger. The notebook splits and cross-validates by group.
- **Best model:** a post-pruned decision tree, 51 leaves, test F1 0.757 (accuracy 83.7%). Tuned logistic regression: 0.702 at threshold 0.33, with recall 79.8%.
- **Drivers:** lead time, then special requests, channel (Online) and price. Bookings made 151+ days ahead at over 100 euros cancel 98% of the time (3,055 bookings).
- **Blind spot:** both models catch only 17% of Corporate cancellations.
- **Data issues:** 37 arrivals on 29 February 2018, children counts of 9 and 10, 191 Online rooms priced at 0.
- **Overbooking, checked later:** the first version recommended overbooking by the expected number of cancellations. A backtest on 550 arrival dates showed two problems. The model's score overstates the count by 25% (leaf cancellation rates add up correctly). And bookings don't cancel independently: a plan built to fall short on 5% of nights fell short on 18.4%. Counting each group booking as one decision brought that to 10.5%, and to 4.9% in July to December 2018. From September 2017 to January 2018 whole months ran at 18% to 68% of the expected count. See [`../strategy_review.md`](../strategy_review.md).

## What it changed in the library

Running the recipes on this data found 2 bugs and 9 gaps:

| Found | Fix |
|---|---|
| `leakage_scan` crashed on any text column | bug fixed, regression test added |
| `segment_performance` reported recall 0 (and a flag) for Complementary, which has no cancellations | bug fixed: undefined metrics are NaN and never flagged |
| `missing_and_duplicates` reported 0 duplicates; the unique ID hid 10,275 copies | new `duplicate_rows_ignoring_id` |
| No way to notice rows that are one event | new recipe `duplicate_groups` |
| Splits and CV were random only; the tree recipe picked a 781-leaf tree that memorized groups | `group_col` on `stratified_split`, `groups` on `hyperparameter_search` and `cross_validation_stability` |
| Logistic recipe didn't converge (separation) and kept 8 non-significant features | new recipe `logit_pvalue_elimination` |
| Nothing checked the log-odds shape (price rises then falls) | new recipe `logit_linearity_check` |
| No threshold route without agreed costs | new recipe `threshold_from_curves` |
| No money translation without agreed costs | new recipe `value_capture` |
| `domain_rules` couldn't catch a date that doesn't exist | new `date_parts` input |
| Tree recipe gave no readable rules | `decision_tree_pruned` now returns `rules` |

After the fixes, the library route (60/20/20 grouped split) gets test F1 0.721 for logistic regression and 0.778 for a 154-leaf tree. The notebook (70/30 grouped split) gets 0.702 and 0.757. Different splits, same ordering and a similar gap between the models.

## Rerun

```
cd ds-assistant
python cases/inn_hotels/library_vs_notebook.py
cd cases/inn_hotels && jupyter nbconvert --to notebook --execute --inplace INNHotels_FullCode_Solution.ipynb
```
