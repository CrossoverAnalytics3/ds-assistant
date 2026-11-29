# Stage 1: Decision context

Goal: write the decision contract before touching data.
Inputs: a conversation with the business owner
Output: `cases/<case>.md`, filled from `cases/_template.md`

1. What decision will this change?
   Measure: one sentence naming who acts, on what, and when
   Rule: no decision -> stop and treat it as a reporting request
   Recipe: none
2. What is one unit, and what's the target?
   Measure: the unit (booking, machine, customer) and the target's exact definition
   Rule: the target must be known only after the moment of decision
   Recipe: none
3. When is the prediction made, and what's known then?
   Measure: a list of fields available at decision time
   Rule: any field filled in after that moment is banned from features
   Recipe: none
4. What does each kind of error cost?
   Measure: cost of a miss, cost of a false alarm, value of a catch (in money)
   Rule: costs come from the business owner, written down, with a date
   Recipe: none (used later by threshold_from_cost and business_impact)
5. What happens today without a model?
   Measure: the current rule and its results (the baseline policy)
   Recipe: none (used later by baseline_comparison and business_impact)
5a. What are we assuming, and what would change the decision?
   Measure: every term defined, every assumption listed, and the result that would reverse the recommendation, written before the data is opened
   Rule: no result could reverse it -> the decision is already made; say so and skip the analysis
   Recipe: none
5c. How big and how final is the decision?
   Measure: repeated or one-off, share of the budget at stake, reversible or permanent, whether outcomes share a cause
   Rule: one-off, large or permanent -> expected value alone won't carry the recommendation (Stage 5, question 11b)
   Recipe: none
5b. Is this a product question rather than a prediction?
   Measure: whether the decision is about a metric, a launch, an experiment or a metric that moved
   Rule: yes -> the product track: metrics (Stage 6), experiments (Stage 7), no experiment possible (Stage 8), a metric moved (Stage 9)
   Recipe: none
6. Is this an experiment rather than a model?
   Measure: whether the question is "does X cause Y?"
   Rule: causal question + ability to randomize -> plan an A/B test, size it now
   Recipe: power_sample_size
7. What would success be worth?
   Measure: a back-of-envelope value with the costs from question 4
   Rule: if a perfect model can't pay for the work, stop here
   Recipe: business_impact

Output: the decision contract (text, with the owner's name and date)
Gate: no data access until questions 1 to 5 have answers
