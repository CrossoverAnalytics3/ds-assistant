# Weekly trading read (synthetic lodging business)

A leader asks on Monday: net booking value growth slowed last week; why, and what do we do? This case answers in four lines, and shows every step behind them.

[`weekly_trading_read.ipynb`](weekly_trading_read.ipynb) (rendered: `weekly_trading_read.html`) runs the routine from [`THINKING.md`](../../THINKING.md) with library recipes:

| Step | Question | Recipe |
|---|---|---|
| 1 | Is it real? | `metric_anomaly_flag` (each day against its own weekday normal) |
| 2 | Compared with what? | YoY growth by week and segment |
| 3 | Which input moved? | `metric_tree_decomposition` (visits × conversion × booking value × kept share) |
| 4 | Where? | `metric_drop_drilldown` on the YoY gap |
| 5 | Why? Rival explanations | `before_after_placebo`, `hypothesis_ledger`, `mix_rate_decomposition` |
| 6 | What is each piece worth? | a waterfall from last week's growth to this week's |
| 7 | So what? | act, account for, or let go, with owner and date |

## The data

`make_data.py` generates two years of daily data by market, product, platform and channel, and plants 4 causes in the last week. The notebook never reads that list; an answer key at the end compares what the read found with what was planted. It found all 4, and one more detail: the app checkout problem also hit vacation rentals, which made a healthy segment look like it slowed.

```
python make_data.py
jupyter nbconvert --to notebook --execute --inplace weekly_trading_read.ipynb
```

The data is synthetic and describes no real company. The take rate in the paid-search step (13%) is an assumption; the notebook reports the break-even rate so a real one can be dropped in.
