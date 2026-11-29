# Product analytics case

`product_case.ipynb` (and the rendered `product_case.html`) works through the product track of the library on two public datasets:

- **Online Retail II** (UCI; a UK online gift wholesaler, Dec 2009 to Dec 2011): define the metrics, set a goal against a real baseline, and diagnose why April 2011 revenue fell 22%.
- **Cookie Cats** (a mobile game's randomized test, 90,189 players): read an experiment that moved the first gate from level 30 to level 40, and make the ship decision.

Run `python get_data.py` first. Both files come from GitHub mirrors (the original Kaggle and UCI hosts aren't reachable from every environment); the script checks each against a SHA-256 checksum and the dataset's known shape. Two independent Cookie Cats mirrors were compared and are identical. `data/` is git-ignored.

## Findings

| Question | Answer |
|---|---|
| What goal for Sep to Nov 2011? | Year-over-year baseline 3.06M (80% range 2.59M to 3.63M); actual 3.08M. The weekly-pattern model said 1.22M, with a range below zero |
| Why did April 2011 fall 22%? | A third is the calendar (21 vs 23 trading days). Nearly all the rest is existing customers buying less: smaller orders in both regions and a few lapsed international accounts. New-customer revenue held steady once measured with a fixed lookback; the naive count invented a collapse |
| Move Cookie Cats' gate to level 40? | No: 7-day retention fell 19.0% to 18.2% (-4.3% relative, 95% CI -7.0% to -1.6%, p = 0.002) |
| Did April's customers leave, or skip a month? | Mostly skipped. Month-to-month retention hit its low (30.9%), and 33.0% of the skippers ordered again in May, against 28.0% the year before |
| Would day-1 retention have called the gate test? | No. It predicts day-7 retention player by player (32.8% vs 7.2%), yet it moved -1.3% (p = 0.074) while day-7 moved -4.3% |

## What it changed in the library

- `goal_from_forecast` failed on real seasonal data; it now defaults to a year-over-year baseline and warns when a range includes negative totals.
- New recipe `calendar_adjusted_change` (stage 9: is it the calendar?).
- New recipe `new_vs_returning` (stage 6: "new" with a fixed lookback and a history check).
- A later review ([`../strategy_review.md`](../strategy_review.md)) added `growth_accounting` (flows behind the active count) and `proxy_metric_validation` (does the quick metric stand for the slow one), both now used here.
