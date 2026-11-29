---
id: llm_eval_harness
title: Score LLM output against labeled examples
stage: 5
category: text
use_when: Any LLM extraction or classification step, before launch and after every prompt or model change.
entry: llm_eval_harness
inputs:
  - predictions: list of predicted records (dicts, or None for a failure)
  - gold: list of labeled records, same order
  - fields: fields to score
  - normalize: lower-case and strip strings before comparing
returns: dict with field_accuracy, exact_match (all fields right), failure_rate, errors (examples of wrong fields)
prechecks:
  - the gold set was labeled by someone who knows the business, and not used to write the prompt
requires: [pandas]
source: [support tickets project]
---
## Read it
Field accuracy shows which field is weak. Fix that field's instructions or allowed values, then rerun the same gold set; that's your regression test. Keep 50 to 200 labeled examples aside and never tune the prompt on them, the same rule as a test set.

## Report as
"On {n} labeled tickets, severity is right {acc_severity:.0%} of the time and product {acc_product:.0%}; {exact_match:.0%} are fully right."

## Common mistakes
- Judging a prompt by reading 5 outputs.
- Tuning the prompt on the evaluation examples.

## Code
```python
import pandas as pd


def llm_eval_harness(predictions, gold, fields, normalize=True):
    if len(predictions) != len(gold):
        raise ValueError("predictions and gold must be the same length")
    norm = (lambda v: v.strip().lower() if isinstance(v, str) else v) if normalize else (lambda v: v)
    hits = {f: 0 for f in fields}
    exact, failures, errors = 0, 0, []
    for i, (p, g) in enumerate(zip(predictions, gold)):
        if p is None:
            failures += 1
            continue
        all_ok = True
        for f in fields:
            ok = norm(p.get(f)) == norm(g.get(f))
            hits[f] += ok
            if not ok:
                all_ok = False
                if len(errors) < 50:
                    errors.append({"index": i, "field": f, "predicted": p.get(f), "gold": g.get(f)})
        exact += all_ok
    n = len(gold)
    return {"n": n, "field_accuracy": {f: hits[f] / n for f in fields},
            "exact_match": exact / n, "failure_rate": failures / n,
            "errors": pd.DataFrame(errors)}
```
