---
id: hypothesis_ledger
title: Which explanation do the facts favor, and what would settle it?
stage: 16
category: judgment
use_when: Several explanations are on the table (yours, a stakeholder's, a skeptic's, "nothing happened"), evidence is coming in from conversations and analyses, and you need to keep all of them alive until the facts separate them.
entry: hypothesis_ledger
inputs:
  - hypotheses: dict of hypothesis name to prior probability (they're normalized), or a list of names for equal priors
  - evidence: list of dicts, each with item (what was seen or heard), source (who or which run), likelihoods (hypothesis name to the chance of seeing this item if that hypothesis were true) and optionally reliability (0 to 1, default 1)
  - candidate_tests: list of dicts, each with test (a name) and outcomes (outcome name to a dict of hypothesis name to the chance of that outcome), or None
returns: dict with posterior (probability per hypothesis), leader, leader_margin (leader minus runner-up), table (prior, posterior and each item's likelihood per hypothesis), diagnosticity (per item, how strongly it separates the hypotheses, and whether it barely does), most_influential (the item that moved the odds most), tests (expected information each candidate test would give, best first) and warnings
prechecks:
  - one hypothesis covers "something else, none of the above"
  - each likelihood is a judgment written before looking at which hypothesis it helps
requires: [numpy, pandas]
source: [general practice]
---
## Read it
Each item of evidence is scored once per hypothesis: if this hypothesis were true, how likely would we be to see this? Bayes' rule turns those scores into updated odds. Two habits come with it:

- **Evidence that fits everything proves nothing.** An item with the same likelihood under every hypothesis doesn't move the odds, however vivid it is. `diagnosticity` flags those items. Most of what people say in meetings lands there, and it's still worth hearing, because it tells you what they've seen.
- **Look for what would hurt the leader.** One item that's unlikely under the favorite does more work than five that fit it. That's the core of analysis of competing hypotheses: the hypothesis left standing is the one with the least evidence against it.

`reliability` discounts a source you can't check (secondhand, an old report, an interested party). At 0 the item counts for nothing; at 1 it counts in full.

`tests` ranks the next analyses by expected information (in bits): how much each would shrink the uncertainty, given today's odds. Run the top one. A test whose outcomes are equally likely under every hypothesis is worth 0, however interesting.

The numbers are judgments made explicit. Written down, each one can be seen and disputed, and a new fact changes the odds by a stated amount.

## Report as
"Today the evidence favors {leader} at about {p:.0%}, ahead of {runner_up} at {q:.0%}. The item that moved it most was {most_influential}. The test that would separate them best is {test}."

## Common mistakes
- No "something else" hypothesis. The odds then sum to 1 over the options someone happened to name.
- Scoring likelihoods after deciding which hypothesis you favor.
- Counting the same fact twice because two people repeated it.
- Treating a 55% leader as settled. Report the margin, and keep the runner-up alive.

## Code
```python
import numpy as np
import pandas as pd


def hypothesis_ledger(hypotheses, evidence, candidate_tests=None):
    if isinstance(hypotheses, dict):
        names = list(hypotheses)
        prior = np.array([float(hypotheses[h]) for h in names])
    else:
        names = list(hypotheses)
        prior = np.ones(len(names))
    if len(names) < 2 or (prior < 0).any() or prior.sum() <= 0:
        raise ValueError("need at least 2 hypotheses with non-negative priors")
    prior = prior / prior.sum()
    warnings = []
    if not any(k in h.lower() for h in names for k in ("else", "other", "none of", "unknown")):
        warnings.append("no 'something else' hypothesis: the odds only cover the options named")

    post = prior.copy()
    rows, diag, moves = {}, [], []
    for i, e in enumerate(evidence):
        lk = e.get("likelihoods", {})
        missing = [h for h in names if h not in lk]
        if missing:
            raise ValueError(f"item {i} ({e.get('item')}): no likelihood for {missing}")
        L = np.array([float(lk[h]) for h in names])
        if ((L < 0) | (L > 1)).any():
            raise ValueError(f"item {i}: likelihoods must be between 0 and 1")
        r = float(e.get("reliability", 1.0))
        L = r * L + (1 - r) * L.mean()
        before = post.copy()
        post = post * L
        if post.sum() == 0:
            raise ValueError(f"item {i} rules out every hypothesis; give 'something else' a nonzero likelihood")
        post = post / post.sum()
        label = str(e.get("item", f"item {i}"))
        rows[label] = L
        hi, lo = L.max(), L.min()
        ratio = hi / lo if lo > 0 else float("inf")
        diag.append({"item": label, "source": e.get("source", ""), "max_ratio": ratio,
                     "favors": names[int(L.argmax())], "hurts": names[int(L.argmin())],
                     "barely_separates": bool(ratio < 1.5)})
        moves.append((label, float(np.abs(post - before).sum() / 2)))

    table = pd.DataFrame(rows, index=names)
    table.insert(0, "prior", prior)
    table["posterior"] = post
    order = np.argsort(-post)
    leader, runner = names[order[0]], names[order[1]]

    def entropy(p):
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    tests = []
    for t in candidate_tests or []:
        h0, gain = entropy(post), 0.0
        for outcome, lk in t["outcomes"].items():
            L = np.array([float(lk[h]) for h in names])
            p_out = float((post * L).sum())
            if p_out > 0:
                gain += p_out * (h0 - entropy(post * L / p_out))
        tests.append({"test": t["test"], "expected_bits": gain})
    tests.sort(key=lambda x: -x["expected_bits"])
    if post[order[0]] - post[order[1]] < 0.2:
        warnings.append(f"close call: {leader} leads {runner} by under 20 points")
    return {"posterior": dict(zip(names, map(float, post))), "leader": leader,
            "leader_margin": float(post[order[0]] - post[order[1]]), "table": table,
            "diagnosticity": pd.DataFrame(diag), "most_influential": max(moves, key=lambda m: m[1])[0] if moves else None,
            "tests": tests, "warnings": warnings}
```
