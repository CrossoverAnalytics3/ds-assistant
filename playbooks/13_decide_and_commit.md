# Stage 13: Decide and commit

Goal: turn the analysis into a decision someone can act on, with the bet sized to what a loss would cost and a date to check it.
Inputs: results (Stages 5, 7, 8 or 9), the reaction map (Stage 12), the decision contract (Stage 1)

1. Is this a repeated small bet or a single large one?
   Measure: how often the decision repeats, the share of the budget at stake, whether it can be undone
   Rule: small, repeated, reversible -> expected value is the right guide, move fast
   Rule: large, one-off or permanent -> size it by what happens on the bad path
   Recipe: ensemble_vs_time_average
2. Do the bad outcomes arrive together?
   Recipe: clumped_outcome_simulation
3. Which things at stake can't be put on one scale?
   Measure: the values named separately (revenue, user trust, team capacity, legal exposure) with the evidence for each
   Rule: a weighted score across them hides the decision inside the weights; show the trade-off and let the owner make it
   Recipe: none
4. What is good enough?
   Measure: the bar an option must clear, set before options are compared (the Success line in the case file)
   Rule: the first option that clears the bar on every value wins; searching for the best one costs more than the difference
   Recipe: none
5. Does the conclusion survive the other framing?
   Measure: the same result stated both ways ("18% of players are still here on day 7" and "82% are gone")
   Rule: the recommendation flips with the wording -> the wording was doing the work
   Recipe: none
6. What would change our mind, and when do we look?
   Measure: a tripwire: the metric, the threshold and the date that would reverse the decision
   Rule: no tripwire -> nobody will reverse it, whatever happens
   Recipe: drift_psi, metric_anomaly_flag
7. Does our own memo pass the audit?
   Rule: run Stage 10 on it before it goes out
   Recipe: none
8. Write it.
   Measure: one page, in this order: the answer in one sentence; what happened and why (the 2 or 3 findings that carry it); the 3 to 5 moves, each with an owner; what it costs; what it returns, as a range; what we don't know; the counter-move we expect; the tripwire
   Rule: every move traces to a finding, and every finding to an exhibit; a move with no finding behind it is a wish
   Rule: the return is a range with the chance of losing money next to it
   Recipe: business_case_range, sensitivity_tornado

Output: a decision memo with a named owner, a tripwire and a review date
Gate: the memo states what would reverse the decision
