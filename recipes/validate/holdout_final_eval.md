---
id: holdout_final_eval
title: Open the test set once
stage: 5
category: validate
use_when: Exactly once, after the model, features and threshold are all frozen.
entry: holdout_final_eval
inputs:
  - model: final fitted model
  - X_test: test features
  - y_test: test target
  - metric_fns: "dict of metric name -> function(y_true, y_pred_or_prob)"
  - lock_path: file that records the evaluation (a second run is refused)
  - predict: proba (use predict_proba[:, 1]) or label (use predict)
  - threshold: applied to probabilities for label metrics, or None
  - force_reason: text explaining why a second evaluation is justified, or None
returns: dict with metrics, data_hash, evaluated_at, and the lock record
prechecks:
  - model, features and threshold were chosen without test data
requires: [numpy, pandas]
source: [INN Hotels]
---
## Read it
The test score is the number you report. A second look turns the test set into another validation set, and the reported score stops being honest. The lock file records the test data's hash and the time. Rerunning requires a written reason, which is stored in the file.

## Report as
"On data the model never saw during development, it scored {metrics}."

## Common mistakes
- Peeking at test, tweaking, and peeking again (INN Hotels).

## Code
```python
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def holdout_final_eval(model, X_test, y_test, metric_fns, lock_path, predict="proba",
                       threshold=None, force_reason=None):
    lock = Path(lock_path)
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(pd.DataFrame(X_test), index=True)
                               .to_numpy().tobytes()).hexdigest()[:16]
    history = json.loads(lock.read_text()) if lock.exists() else []
    if history and not force_reason:
        raise RuntimeError(f"test set already evaluated at {history[-1]['evaluated_at']}; "
                           "pass force_reason to override (it will be recorded)")
    out = model.predict_proba(X_test)[:, 1] if predict == "proba" else model.predict(X_test)
    if threshold is not None and predict == "proba":
        out = (out >= threshold).astype(int)
    metrics = {name: float(f(np.asarray(y_test), out)) for name, f in metric_fns.items()}
    record = {"evaluated_at": datetime.now(timezone.utc).isoformat(), "data_hash": data_hash,
              "metrics": metrics, "threshold": threshold, "force_reason": force_reason}
    lock.write_text(json.dumps(history + [record], indent=2))
    return record
```
