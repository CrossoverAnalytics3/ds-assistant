---
id: text_classification_baseline
title: Classify text with TF-IDF and logistic regression
stage: 4
category: text
use_when: Labeled text (support tickets, reviews, emails) to sort into categories. Run this before any LLM approach; it's cheap, fast and often good enough.
entry: text_classification_baseline
inputs:
  - train_texts: list of training texts
  - train_labels: training labels
  - val_texts: validation texts
  - val_labels: validation labels
  - top_terms: number of top terms to show per class
returns: dict with model, macro_f1, report (per-class precision, recall, f1), top_terms per class
prechecks:
  - split done before fitting the vectorizer (it lives inside the pipeline)
requires: [numpy, pandas, scikit-learn]
source: [support tickets project]
---
## Read it
Macro F1 weights every class equally, so rare categories count. The top terms per class are a sanity check: if "unsubscribe" drives the "billing" class, labels may be noisy. If an LLM later scores only a little higher, this baseline wins on cost and speed.

## Report as
"A keyword model sorts tickets with {macro_f1:.0%} macro F1; it's weakest on '{worst_class}'."

## Common mistakes
- Jumping to an LLM without a baseline to beat.
- Fitting the vectorizer on all text before the split.

## Code
```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline


def text_classification_baseline(train_texts, train_labels, val_texts, val_labels, top_terms=8):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]).fit(train_texts, train_labels)
    pred = model.predict(val_texts)
    report = pd.DataFrame(classification_report(val_labels, pred, output_dict=True,
                                                zero_division=0)).T
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    clf = model.named_steps["clf"]
    coefs = clf.coef_ if len(clf.classes_) > 2 else np.vstack([-clf.coef_[0], clf.coef_[0]])
    terms = {c: vocab[np.argsort(coefs[i])[::-1][:top_terms]].tolist()
             for i, c in enumerate(clf.classes_)}
    return {"model": model, "macro_f1": float(f1_score(val_labels, pred, average="macro")),
            "report": report, "top_terms": terms}
```
