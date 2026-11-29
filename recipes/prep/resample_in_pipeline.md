---
id: resample_in_pipeline
title: Handle class imbalance without leaking
stage: 4
category: prep
use_when: target_balance flagged imbalance and class_weight alone isn't enough.
entry: resample_in_pipeline
inputs:
  - preprocessor: unfitted ColumnTransformer (from build_preprocessor), or None
  - model: unfitted classifier
  - method: smote (oversample the minority), undersample (shrink the majority), or none
  - seed: random seed
returns: unfitted imblearn Pipeline (prep, resampler, model)
prechecks:
  - imbalanced-learn is installed
  - evaluation happens on untouched validation data (the pipeline resamples only during fit)
requires: [imbalanced-learn, scikit-learn]
source: [EasyVisa, ReneWind]
---
## Read it
Inside an imblearn Pipeline, resampling runs only on `fit`, so cross-validation folds and validation data keep their real class mix. Resampling shifts predicted probabilities upward, so pick the threshold afterwards on validation (threshold_from_cost).

Try `class_weight='balanced'` first; it's simpler and often as good.

## Report as
"Balanced classes inside training only; validation keeps the real {minority_share:.1%} rate."

## Common mistakes
- Running SMOTE on the whole dataset before splitting (synthetic copies of test rows end up in train).
- Reading resampled-model probabilities as real probabilities.

## Code
```python
def resample_in_pipeline(preprocessor, model, method="smote", seed=1):
    try:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline
        from imblearn.under_sampling import RandomUnderSampler
    except ImportError as e:
        raise ImportError("pip install imbalanced-learn, or use class_weight='balanced'") from e
    steps = []
    if preprocessor is not None:
        steps.append(("prep", preprocessor))
    if method == "smote":
        steps.append(("resample", SMOTE(random_state=seed)))
    elif method == "undersample":
        steps.append(("resample", RandomUnderSampler(random_state=seed)))
    elif method != "none":
        raise ValueError("method must be smote, undersample or none")
    steps.append(("model", model))
    return Pipeline(steps)
```
