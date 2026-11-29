---
id: target_encode
title: Encode a category with hundreds of levels
stage: 4
category: prep
use_when: A categorical column has too many levels for one-hot (zip code, product ID, employer).
entry: target_encode
inputs:
  - train_X: training features
  - train_y: training target
  - others: list of other feature tables (val, test)
  - cols: high-cardinality columns
  - seed: random seed for the internal cross-fitting
returns: dict with train (encoded via cross-fitting), others (encoded with the full-train fit), encoder
prechecks:
  - split done; encoder fit on train only
requires: [scikit-learn, pandas]
source: [general practice]
---
## Read it
Each level becomes a smoothed average of the target for that level. sklearn's `fit_transform` cross-fits on train, so a row's own target never feeds its own encoding. That's the whole point; don't replace it with `fit` then `transform` on train.

## Report as
"Replaced '{col}' ({n_levels} levels) with a smoothed target rate learned on train."

## Common mistakes
- `encoder.fit(train).transform(train)`: each row sees its own label and the model overfits.

## Code
```python
import pandas as pd
import sklearn
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.multiclass import type_of_target


def target_encode(train_X, train_y, others, cols, seed=0):
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):  # 1.9 moved shuffling into the cv argument
        split = StratifiedKFold if type_of_target(train_y) in ("binary", "multiclass") else KFold
        enc = TargetEncoder(cv=split(5, shuffle=True, random_state=seed))
    else:
        enc = TargetEncoder(random_state=seed)
    tr = train_X.copy()
    tr_enc = enc.fit_transform(train_X[cols], train_y)
    names = [f"{n}_te" for n in enc.get_feature_names_out()]
    tr[names] = tr_enc
    tr = tr.drop(columns=cols)
    outs = []
    for o in others:
        o = o.copy()
        o[names] = enc.transform(o[cols])
        outs.append(o.drop(columns=cols))
    return {"train": tr, "others": outs, "encoder": enc}
```
