---
id: sensitivity_tornado
title: Which assumption does the answer hang on?
stage: 14
category: strategy
use_when: A recommendation rests on a model with several assumptions (a business case, a sizing, a forecast) and you need to know which ones could flip it.
entry: sensitivity_tornado
inputs:
  - model: a function that takes the assumptions as named arguments and returns one number
  - base: dict of assumption name to its base value
  - ranges: dict of assumption name to (low, high); assumptions left out stay at base
  - threshold: the output value at which the decision changes (0 for a net present value), or None
returns: dict with base_output and table (per assumption, the output at its low and high values, the swing, and a flips flag that is True when moving it changes the decision), sorted by swing
prechecks:
  - low and high are plausible ends for each assumption, set by someone who'd know
requires: [pandas]
source: [general practice]
---
## Read it
Each assumption moves through its range while the others hold still. The table ranks them by how far the answer swings.

Two uses:
- **Where to dig.** Research the top of the table. An assumption at the bottom can be wrong by a wide margin and nothing changes.
- **What to tell the room.** "This works unless X falls below Y" is a statement an executive can act on and later check. Any row where `flips` is True is one of those.

One-at-a-time movement understates risk when assumptions move together (price falls when volume disappoints). For the joint picture use `business_case_range` or `market_size_range`.

## Report as
"The base case gives {base_output:,.0f}. The answer depends most on {top}: across its range the result runs from {low:,.0f} to {high:,.0f}. It changes the decision if {top} goes beyond {value}. {bottom} barely matters."

## Common mistakes
- Flexing every assumption by the same plus or minus 10%. Some are known to 2% and some to a factor of 3.
- Presenting 12 sensitivities. Show the 3 that matter and say the rest don't.
- Forgetting that assumptions move together.

## Code
```python
import pandas as pd


def sensitivity_tornado(model, base, ranges, threshold=None):
    base_out = float(model(**base))
    rows = []
    for name, (low, high) in ranges.items():
        if name not in base:
            raise ValueError(f"{name} is not in base")
        lo_out = float(model(**{**base, name: low}))
        hi_out = float(model(**{**base, name: high}))
        row = {"assumption": name, "output_at_low": lo_out, "output_at_high": hi_out,
               "swing": abs(hi_out - lo_out)}
        if threshold is not None:
            go = base_out >= threshold
            row["flips"] = bool((lo_out >= threshold) != go or (hi_out >= threshold) != go)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("assumption").sort_values("swing", ascending=False)
    return {"base_output": base_out, "table": table}
```
