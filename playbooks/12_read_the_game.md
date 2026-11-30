# Stage 12: Read the game

Goal: predict how people will react to the decision, because the data describes how they behaved under the old rules.
Inputs: the framing (Stage 11), the proposed change

1. Who reacts to this decision?
   Measure: every party whose behavior can change: customers, competitors, channel partners and resellers, suppliers, regulators, other teams, and the team being measured
   Recipe: none
2. What does each one want, and what can each one do?
   Measure: one line per party: goal, options, what they see of your move
   Recipe: none
3. If we do this, what will they do, and what do we do then?
   Measure: the chain of moves traced to its likely end, then read backward to today's choice
   Rule: a plan that only works if nobody responds is a forecast of the past
   Recipe: none
3b. Is the other side's current behavior already their best move?
   Measure: what the customer, partner or competitor expects to happen next, and whether what they're doing makes sense given that
   Rule: customers who expect prices to fall or a better version to arrive are right to wait; a stronger pitch won't move them, so change what waiting costs or what buying now risks (a price guarantee, trade-in, financing)
   Rule: a competitor doing something that looks irrational -> assume they know something or want something different, and find out which
   Recipe: none
3c. Where does a competitor's advantage come from?
   Measure: the source, named: cost position, access to supply or distribution, local presence, a commitment they made early that we didn't
   Rule: copying the visible move without the source behind it copies their costs and leaves their results behind
   Recipe: share_growth_decomposition
4. Will the metric survive becoming a goal?
   Measure: the cheapest ways to move the number without creating value; a guardrail for each
   Rule: no guardrail for a known shortcut -> the shortcut is the plan
   Recipe: proxy_metric_validation, experiment_scorecard
5. Will a full launch behave like the test?
   Measure: effects a 5% test can't show: users affecting each other, sellers repricing, competitors answering, novelty wearing off
   Rule: users interact (marketplace, messaging, shared inventory) -> randomize by cluster
   Recipe: cluster_randomized_readout, novelty_check
6. Is everyone already stuck in a bad, stable pattern?
   Measure: a state where each party is doing its best given the others, and all are worse off (teams racing to send more notifications, sellers racing to discount)
   Rule: nobody can fix it alone -> change the rules (a shared budget, a shared guardrail) instead of asking one side to play nicer
   Recipe: none
7. What commitment makes our position believable?
   Measure: the decision rule, written and shared before the result is known; scope limits agreed before the work starts
   Rule: a ship rule chosen after the readout isn't a rule
   Recipe: sequential_boundaries, experiment_scorecard
8. What will people do by default?
   Measure: the option users, partners or teams land on when nobody coordinates them (the default setting, the round number, last year's plan)
   Recipe: none

Output: a reaction map: party, incentive, likely response, what we do about it
Gate: the recommendation names its most likely counter-move
