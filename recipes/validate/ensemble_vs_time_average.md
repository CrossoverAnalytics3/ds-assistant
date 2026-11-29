---
id: ensemble_vs_time_average
title: Is expected value a safe guide for this bet?
stage: 5
category: validate
use_when: A decision is justified by expected value (probability x payoff) and it's large relative to the budget, repeated on the same pot, or hard to undo.
entry: ensemble_vs_time_average
inputs:
  - outcomes: possible results as multipliers on the staked amount (1.5 = up 50%, 0.6 = down 40%)
  - probs: probability of each outcome (sum to 1)
  - stake_share: share of the budget exposed each round (1.0 = all of it)
  - n_rounds: how many times the bet repeats on the same budget
  - ruin_level: budget level, as a share of the start, that counts as ruin
  - n_sims: simulated paths
  - seed: random seed
returns: dict with ensemble_return (average across many players, per round), time_average_return (what one player compounds at, per round), median_final, mean_final, share_of_paths_losing, prob_ruin, best_stake_share (the stake that maximizes long-run growth) and verdict
prechecks:
  - outcomes and probabilities come from data or an agreed estimate, written in the case file
  - the stake is expressed as a share of the budget that would actually absorb the loss
requires: [numpy]
source: [general practice]
---
## Read it
Expected value answers "what happens on average across many independent players?" One team with one budget lives a single path through time, where results multiply. A loss of 40% needs a gain of 67% to recover, so the path average sits below the expected value, and it can be negative when the expected value is positive.

The classic case: heads +50%, tails -40%. Expected value is +5% per flip. One player compounds at -5.1% per flip, and after 100 flips the median player holds about 0.5% of the starting budget while the average across players is 131 times the start, carried by a few lucky paths.

Three readings:
- **Both positive:** expected value is a fair guide at this stake.
- **Ensemble positive, time average negative:** the bet is good and the stake is too large. `best_stake_share` is the largest sensible exposure; most teams use half of it, because the inputs are estimates.
- **Ensemble negative:** a bad bet at any size.

Expected value stays the right tool for thousands of small, independent, repeatable decisions (scoring bookings, ranking leads): each one is a tiny stake, which is the case where the two averages agree.

## Report as
"On average across many tries this returns {ensemble_return:+.1%} per round. Repeated on one budget at a {stake_share:.0%} stake it compounds at {time_average_return:+.1%} per round, and {prob_ruin:.0%} of paths fall below {ruin_level:.0%} of the start. The stake that grows fastest is {best_stake_share:.0%}."

## Common mistakes
- Quoting expected value for a one-off, irreversible decision. The average over futures you won't get to live is cold comfort.
- Treating `best_stake_share` as safe. It assumes the probabilities are right; overestimating the edge makes the true best stake smaller.
- Measuring the stake against the company's budget when the loss lands on one team's or one quarter's budget.

## Code
```python
import numpy as np


def ensemble_vs_time_average(outcomes, probs, stake_share=1.0, n_rounds=100, ruin_level=0.1,
                             n_sims=10000, seed=0):
    x, p = np.asarray(outcomes, float), np.asarray(probs, float)
    if len(x) != len(p) or (p < 0).any() or abs(p.sum() - 1) > 1e-9:
        raise ValueError("probs must match outcomes, be non-negative and sum to 1")
    if (x < 0).any():
        raise ValueError("outcomes are multipliers (1.0 = no change) and can't be negative")
    if not 0 <= stake_share <= 1:
        raise ValueError("stake_share must be between 0 and 1")

    def log_growth(f):
        m = 1 - f + f * x
        if (m[p > 0] <= 0).any():
            return -np.inf
        return float(np.sum(p[p > 0] * np.log(m[p > 0])))

    mult = 1 - stake_share + stake_share * x
    g = log_growth(stake_share)
    grid = np.linspace(0, 1, 101)
    best = float(grid[int(np.argmax([log_growth(f) for f in grid]))])
    rng = np.random.default_rng(seed)
    paths = np.cumprod(rng.choice(mult, size=(n_sims, n_rounds), p=p), axis=1)
    final = paths[:, -1]
    ensemble = float(np.sum(p * mult) - 1)
    time_avg = float(np.exp(g) - 1) if np.isfinite(g) else -1.0
    if ensemble <= 0:
        verdict = "bad bet: it loses on average at any stake"
    elif time_avg < 0:
        verdict = f"good bet, stake too large: it loses over time at this stake; expose {best:.0%} or less"
    else:
        verdict = "expected value is a fair guide at this stake"
    return {"ensemble_return": ensemble, "time_average_return": time_avg,
            "median_final": float(np.median(final)), "mean_final": float(final.mean()),
            "share_of_paths_losing": float((final < 1).mean()),
            "prob_ruin": float((paths.min(axis=1) < ruin_level).mean()),
            "best_stake_share": best, "verdict": verdict}
```
